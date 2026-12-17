import argparse
from pathlib import Path
from dataset import (
    ISICDataset,
    build_transforms,
    read_metadata,
    split_metadata,
)
from model import SkinLesionClassifier, predict
import torch
from torch.utils.data import DataLoader
from torch import nn
import pandas as pd
import numpy as np
import sklearn.metrics as sklean
from sklearn.metrics import brier_score_loss


def p_auc_tpr(v_gt, v_pred, min_tpr=0.80, sample_weight=None):
    """Computes the area under the AUC above a minumum TPR.

    Args:
        v_gt: ground truth vector (1s and 0s)
        v_p: predictions vector of scores ranging [0, 1]
        min_tpr: minimum true positive threshold (sensitivity)

    Returns:
        Float value range [0, 1]
    """
    if len(np.unique(v_gt)) != 2:
        raise ValueError(
            "Only one class present in y_true. ROC AUC score "
            "is not defined in that case."
        )

    # redefine the target. set 0s to 1s and 1s to 0s
    v_gt = abs(np.asarray(v_gt) - 1)
    v_pred = abs(np.asarray(v_pred) - 1)
    max_fpr = abs(1 - min_tpr)

    # using sklearn.metric functions: (1) roc_curve and (2) auc
    fpr, tpr, _ = sklean.roc_curve(v_gt, v_pred, sample_weight=sample_weight)
    if max_fpr is None or max_fpr == 1:
        return sklean.auc(fpr, tpr)
    if max_fpr <= 0 or max_fpr > 1:
        raise ValueError("Expected min_tpr in range [0, 1), got: %r" % min_tpr)

    # Add a single point at max_fpr by linear interpolation
    stop = np.searchsorted(fpr, max_fpr, "right")
    x_interp = [fpr[stop - 1], fpr[stop]]
    y_interp = [tpr[stop - 1], tpr[stop]]
    tpr = np.append(tpr[:stop], np.interp(max_fpr, x_interp, y_interp))
    fpr = np.append(fpr[:stop], max_fpr)
    partial_auc = sklean.auc(fpr, tpr)
    return (partial_auc)

def undersample_train(train_df, args, ratio=10):
    malignant_df = train_df[train_df["target"]==1]
    benign_df = train_df[train_df["target"]==0]
    n_benign = min(len(benign_df), len(malignant_df)*ratio)
    benign_sampled = benign_df.sample(n=n_benign, random_state=args.seed)
    sampled_df = pd.concat([malignant_df,benign_sampled], ignore_index=True)
    sampled_df_shuffled = sampled_df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    return sampled_df_shuffled


def run_training(args):
    """Build the training pipeline and save the best checkpoint."""
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    metadata = read_metadata(args.data_dir / "train-metadata.csv", training=True)
    train_df, val_df = split_metadata(metadata, seed=args.seed)
    if args.ratio > 0:
        train_df = undersample_train(train_df, args, ratio=args.ratio)
    print("Number of train samples:", len(train_df), "and number of val samples:", len(val_df))

    image_path = args.data_dir / "train-image.hdf5"
    train_dataset = ISICDataset(
        train_df,
        image_path,
        transform=build_transforms(image_size=args.image_size,training=True, use_autocontrast=args.autocontrast, aug=not args.aug),
        training=True,
    )
    val_dataset = ISICDataset(
        val_df,
        image_path,
        transform=build_transforms(image_size=args.image_size,training=False, use_autocontrast=args.autocontrast),
        training=True,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers
    )

    model = SkinLesionClassifier(pretrained=True).to(device)
    crit = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    best_val_pauc = -1.0
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs+1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            images = batch["image"].to(device)
            targets = batch["target"].to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = crit(logits, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * len(targets)
        train_loss = running_loss/len(train_dataset)

        model.eval()
        running_vloss = 0.0
        val_targets = []
        val_probabilities = []
        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(device)
                targets = batch["target"].to(device)
                logits = model(images)
                vloss = crit(logits, targets)
                running_vloss += vloss.item() * len(targets)
                probabilities = torch.sigmoid(logits)
                val_targets.extend(targets.cpu().numpy().tolist())
                val_probabilities.extend(probabilities.cpu().numpy().tolist())
        val_loss = running_vloss / len(val_dataset)
        val_pauc = p_auc_tpr(val_targets, val_probabilities)
        print("Epoch", epoch, "of the", args.epochs,
              "; train_loss:", round(train_loss,4),
              "; val_loss:", round(val_loss, 4),
              "; val_pauc:", round(val_pauc,4))

        if val_pauc > best_val_pauc:
            old_best_val_pauc = best_val_pauc
            best_val_pauc = val_pauc
            torch.save(model.state_dict(), args.checkpoint)
            print("best_vall_pauc updated:", old_best_val_pauc, " ----> ",best_val_pauc)





def run_prediction(args):
  """Load a checkpoint and export submission.csv."""
  if torch.cuda.is_available():
      device = torch.device("cuda")
  else:
      device = torch.device("cpu")

  test_df = read_metadata(args.data_dir / "test-metadata.csv", training=False)
  test_dataset = ISICDataset(
      test_df,
      args.data_dir / "test-image.hdf5",
      transform = build_transforms(image_size=args.image_size, training=False, use_autocontrast=args.autocontrast),
      training=False,
  )
  test_loader = DataLoader(
      test_dataset,
      batch_size = args.batch_size,
      shuffle = False
  )

  model = SkinLesionClassifier(pretrained=False).to(device)
  earlier_weights = torch.load(args.checkpoint, map_location=device)
  model.load_state_dict(earlier_weights)

  isic_ids, probabilities = predict(model, test_loader, device)

  args.output_dir.mkdir(parents=True, exist_ok=True)
  submission_path = args.output_dir / "submission.csv"
  submission = pd.DataFrame({"isic_id": isic_ids, "target": probabilities})
  submission.to_csv(submission_path, index=False)
  print("Ready: saved; length", len(submission))

def ece_score(y_true, y_prob, n_bins=10):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    bins = np.linspace(0.0, 1.0, n_bins+1)
    ece = 0.0
    bin_accs, bin_confs = [], []
    for i in range(n_bins):
        lower_bound = bins[i]
        upper_bound = bins[i+1]
        if i == n_bins-1:
            selection = (y_prob>=lower_bound) & (y_prob <=upper_bound)
        else:
            selection = (y_prob>=lower_bound) & (y_prob <upper_bound)

        if np.any(selection):
            acc = y_true[selection].mean()
            bin_accs.append(acc)
            conf = y_prob[selection].mean()
            bin_confs.append(conf)
            ece += (selection.sum() / len(y_true))*abs(acc-conf)
        else:
            bin_accs.append(np.nan)
            bin_confs.append(np.nan)

    return ece

def run_calibration(args):
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    metadata = read_metadata(args.data_dir / "train-metadata.csv", training=True)
    _, val_df = split_metadata(metadata,seed=args.seed)

    val_dataset = ISICDataset(
        val_df,
        args.data_dir / "train-image.hdf5",
        transform=build_transforms(image_size=args.image_size, training=False, use_autocontrast=args.autocontrast),
        training=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers
    )

    model = SkinLesionClassifier(pretrained=False).to(device)
    earlier_weights = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(earlier_weights)
    model.eval()

    targets_list = []
    logits_list = []
    with torch.no_grad():
        for batch in val_loader:
            images = batch["image"].to(device)
            targets = batch["target"]
            logits = model(images).cpu()
            targets_list.append(targets)
            logits_list.append(logits)
    logits = torch.cat(logits_list)
    targets=torch.cat(targets_list)
    y_true = targets.numpy()

    probabilities_before = torch.sigmoid(logits).numpy()
    pauc_before = p_auc_tpr(y_true,probabilities_before)
    brier_before = brier_score_loss(y_true, probabilities_before)
    ece_before = ece_score(y_true,y_prob=probabilities_before)

    log_temp = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.LBFGS([log_temp], lr=0.01, max_iter=200)
    crit = nn.BCEWithLogitsLoss()

    def eval_loss():
        optimizer.zero_grad()
        temp = torch.exp(log_temp)
        loss = crit(logits/temp, targets)
        loss.backward()
        return loss
    optimizer.step(eval_loss)
    best_temperature= torch.exp(log_temp).item()

    probabilities_after = torch.sigmoid(logits/best_temperature).numpy()
    pauc_after = p_auc_tpr(y_true, probabilities_after)
    brier_after = brier_score_loss(y_true, probabilities_after)
    ece_after = ece_score(y_true,probabilities_after)

    print("Optimal temperature: ", best_temperature)
    print("Before - pAUC:", pauc_before, "; brier:", brier_before, "; ece:", ece_before)
    print("After - pAUC:", pauc_after, "; brier:", brier_after, "; ece:", ece_after)



if __name__ == "__main__":

  parser = argparse.ArgumentParser(description="ISIC 2024 student lab")

  parser.add_argument(
      "--mode", choices=("train", "predict","calibrate"), default="train"
  )
  parser.add_argument("--data-dir", type=Path, default=Path("data"))
  parser.add_argument(
      "--checkpoint", type=Path, default=Path("outputs/model.pt")
  )
  parser.add_argument(
      "--output-dir", type=Path, default=Path("outputs")
  )
  parser.add_argument("--epochs", type=int, default=5)
  parser.add_argument("--batch-size", type=int, default=32)
  parser.add_argument("--image-size", type=int, default=224)
  parser.add_argument("--lr", type=float, default=1e-3)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--num-workers", type=int, default=0)
  parser.add_argument("--ratio", type=int, default=10)
  parser.add_argument("--autocontrast", action="store_true")
  parser.add_argument("--aug", action="store_true")


  args = parser.parse_args()

  if args.mode == "train":
      run_training(args)
  elif args.mode == "predict":
      run_prediction(args)
  else:
      run_calibration(args)
