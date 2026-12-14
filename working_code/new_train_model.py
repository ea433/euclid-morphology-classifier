import torch
import wandb
import time
from torch import nn
from torch.utils.data import DataLoader, random_split
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score 
from datetime import datetime

from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv(usecwd=True), override=True)

from prepare_dataset import prep_dataset
from galaxy_dataset import GalaxyDataset
from galaxy_model import create_model, save_model
from prepare_dataset import PROJECT_ROOT, label_columns

USE_PRETRAINED = True # false for own CNN
MAX_EPOCHS = 100 # changed testing FR8 - old 100
PATIENCE = 10 # changed testing FR8 - old 10
N_SAMPLES = None
SEED = 42
USE_CLASS_WEIGHTS = False # FR9 Class Weighting 
USE_AUGMENTATION = True # FR4 Data Augmentation (only for training data)
RELIABILITY_THRESHOLD = None # FR3 Reliability filter (only for training data) - 0.6 standard 
LABEL_SMOOTHING = 0.1 # FR5 Label Smoothing (only for training data) / 0.0 means no label smoothing, 0.1 means 10%
ROTATION = "rot90" # FR4 Data Augmentation (only for training data) / "free" means free rotation, "rot90" means only 90 degree rotations 
# / testing if only 90% rotations augment data but do not present them as problem morphologies
USE_COLOUR = True
RESUME_FROM = "models/model_convnext_nall_nocw_augrot90_norel_ls0.1_seed42_colour_lr3e-06_best.pt"

USE_PLATEAU = False
PLATEAU_PATIENCE = 3
PLATEAU_FACTOR = 0.5

CLASS_NAMES = ["Smooth", "Featured/Disk", "Problem"]

def stratified_split(df, seed=42):
    """Split 70/15/15 so every subset keeps the same class balance (FR6)."""
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["label"], random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"], random_state=seed
    )
    return train_df, val_df, test_df
    
def report_class_balance(full_df, subsets):
    """Print the class proportions per subset and check they're within 1 percentage point."""
    full = full_df["label"].value_counts(normalize=True).sort_index() * 100
    print("Full dataset:", ", ".join(f"{CLASS_NAMES[i]} {full[i]:.1f}%" for i in full.index))

    for name, subset in subsets.items():
        part = subset["label"].value_counts(normalize=True).sort_index() * 100
        max_diff = (part - full).abs().max()
        print(f"{name} ({len(subset)}):",
              ", ".join(f"{CLASS_NAMES[i]} {part[i]:.1f}%" for i in part.index),
              f"| max difference {max_diff:.2f} pp",
              "ACCEPTABLE" if max_diff <= 1 else "UNACCEPTABLE")


def train_model():
    torch.manual_seed(SEED)
    run_start = time.time()
    print(f"Run started: {datetime.now():%Y-%m-%d %H:%M:%S}")
    df = prep_dataset(n_samples=N_SAMPLES, seed=SEED, image_set = "colour" if USE_COLOUR else "grey") # change seed for different galaxy set; changed testing FR8       
    valid_images = df[df["image_exists"]]

    class_counts = valid_images["label"].value_counts().sort_index()
    for i, count in class_counts.items():
        print(f"{CLASS_NAMES[i]}: {count}")

     # Step 2: Stratified 70/15/15 split (FR6)
    train_df, val_df, test_df = stratified_split(valid_images, seed=42)
    report_class_balance(valid_images, {"Train": train_df, "Validation": val_df, "Test": test_df})

    if RELIABILITY_THRESHOLD is not None:
        before = len(train_df)
        train_df = train_df[train_df[label_columns].max(axis=1) >= RELIABILITY_THRESHOLD]
        print(f"Reliability filter: kept {len(train_df)} of {before} training galaxies")
        print(train_df["label"].value_counts().sort_index()) # shows how many of each class remains because a lot will contain problem

    train_dataset = GalaxyDataset(train_df, augment=USE_AUGMENTATION, rotation=ROTATION, colour=USE_COLOUR)
    val_dataset = GalaxyDataset(val_df, colour=USE_COLOUR)
    test_dataset = GalaxyDataset(test_df, colour=USE_COLOUR)   # only used for the final evaluation

    # Step 3: Create DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    images, labels = next(iter(train_loader))
    print("Batch image shape:", images.shape)

    # Step 4: Initialize the CNN
    model = create_model(use_pretrained=USE_PRETRAINED, use_colour=USE_COLOUR)  # FR2 Pretrained ConvNeXt + colour images (FR+)

    if RESUME_FROM is not None:
        checkpoint = torch.load(RESUME_FROM, map_location="cpu")
        model.load_state_dict(checkpoint["state_dict"])
        print(f"Resumed weights from {RESUME_FROM}")

    device = "cuda" if torch.cuda.is_available() else "cpu"  
    model = model.to(device)                                  
    print("Using device:", device)  

    # Step 5: Define loss function and optimizer

    class_weights = None
    if USE_CLASS_WEIGHTS:
        counts = train_df["label"].value_counts().sort_index()
        weights = len(train_df) / (len(CLASS_NAMES) * counts)
        print("Class weights:", dict(zip(CLASS_NAMES, weights.round(2).tolist())))
        class_weights = torch.tensor(weights.values, dtype=torch.float32).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=LABEL_SMOOTHING) # FR5 Label Smoothing
    else:
        print("Class weights: off")
        criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING) # FR5 Label Smoothing
 
    learning_rate = 0.000003 if USE_PRETRAINED else 0.001 # lower lr pretrained
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    scheduler = None
    if USE_PLATEAU:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=PLATEAU_FACTOR, patience=PLATEAU_PATIENCE) # for loss, use mode min where lower is better

    # Step 6: Train for five epochs
    best_f1 = -1
    best_epoch = 0
    epochs_without_improvement = 0
    
    run_name = (
    f"model_{'convnext' if USE_PRETRAINED else 'cnn'}"
    f"_n{N_SAMPLES or 'all'}"
    f"_{'cw' if USE_CLASS_WEIGHTS else 'nocw'}"
    f"_{('aug' + ROTATION) if USE_AUGMENTATION else 'noaug'}"
    f"_{'rel' + str(int(RELIABILITY_THRESHOLD*100)) if RELIABILITY_THRESHOLD is not None else 'norel'}"
    f"_ls{LABEL_SMOOTHING}"
    f"_seed{SEED}.pt"
    f"_{'colour' if USE_COLOUR else 'grey'}"
    f"_lr{learning_rate}"
    f"{'_plateau' + str(PLATEAU_PATIENCE) if USE_PLATEAU else ''}"
    f"{'_resumed' if RESUME_FROM else ''}"
    )

    model_path = PROJECT_ROOT / "models" / f"model_{run_name}" 

    # FR10 Data Visualisation with wandb
    wandb.init(
        project="euclid-morphology-classifier",
        name=run_name,
        config={
            "model": "convnext_nano" if USE_PRETRAINED else "prototype_cnn",
            "n_samples": N_SAMPLES,
            "seed": SEED,
            "learning_rate": learning_rate,
            "max_epochs": MAX_EPOCHS,
            "PATIENCE": PATIENCE,
            "class_weights": class_weights,
            "augmentation": USE_AUGMENTATION,
            "reliability_threshold": RELIABILITY_THRESHOLD,
            "label_smoothing": LABEL_SMOOTHING,
            "rotation:": ROTATION,
            "colour": USE_COLOUR,
            "learning_rate": learning_rate,
        },
    )
        
    for epoch in range(MAX_EPOCHS):
        epoch_start = time.time()

        model.train()

        total_loss = 0.0
        train_correct, train_total = 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()

            predictions = model(images)

            train_correct += (predictions.argmax(dim=1) == labels).sum().item()
            train_total += labels.size(0)

            loss = criterion(predictions, labels)

            loss.backward()

            optimizer.step()

            total_loss += loss.item() * images.size(0)

        average_loss = total_loss / len(train_dataset)
        train_accuracy = train_correct / train_total

        # Step 7: Evaluate on validation data
        model.eval()

        correct = 0
        total = 0  

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)

                predictions = model(images)

                predicted_classes = predictions.argmax(dim=1)

                correct += (predicted_classes == labels).sum().item()
                total += labels.size(0)

        accuracy = correct / total

        print(
            f"Epoch {epoch + 1} | "
            f"Training loss: {average_loss:.4f} | "
            f"Validation accuracy: {accuracy:.2%}"
        )

        # Step 8: Evaluate predictions for each morphology category
        model.eval()
        val_labels, val_preds = [], []  

        val_loss_total = 0.0
        plain_criterion = nn.CrossEntropyLoss() # unweighted for comparable runs
        confusion = torch.zeros((3, 3), dtype=torch.int64)

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)

                predictions = model(images)
                val_loss_total += plain_criterion(predictions, labels).item() * labels.size(0)
                predicted_classes = predictions.argmax(dim=1)

                val_labels.extend(labels.cpu().tolist())
                val_preds.extend(predicted_classes.cpu().tolist())
                
                for actual, predicted in zip(labels, predicted_classes):
                    confusion[actual.item(), predicted.item()] += 1 # added .item() 

        val_loss = val_loss_total / len(val_labels)

        #FR11: reporting baseline comparison
        val_baseline = max(val_labels.count(c) for c in range(len(CLASS_NAMES))) / len(val_labels)
        print(f"Validation accuracy: {accuracy:.2%} | Majority baseline: {val_baseline:.2%}")
        
        print("\nConfusion Matrix:")
        print(confusion.numpy())

        per_class_f1 = f1_score(val_labels, val_preds, average=None, labels=[0, 1, 2], zero_division=0)
        val_smooth_f1, val_featured_f1, val_problem_f1 = per_class_f1

        # FR8: early stopping on validation macro F1
        val_f1 = f1_score(val_labels, val_preds, average="macro")   
        print(f"Epoch {epoch + 1}: validation macro F1 = {val_f1:.3f}")

        if scheduler is not None:
            scheduler.step(val_f1)
        current_lr = optimizer.param_groups[0]["lr"]

        epoch_minutes = (time.time() - epoch_start) / 60
        print(f"[{datetime.now():%H:%M:%S}] Epoch {epoch + 1} took {epoch_minutes:.1f} minutes")

        # FR10 again
        wandb.log({
            "epoch": epoch + 1,
            "training_loss": average_loss,
            "train_accuracy": train_accuracy,
            "validation_accuracy": accuracy,
            "validation__macro_f1": val_f1,
            "validation_smooth_f1": val_smooth_f1,
            "validation_featured_f1": val_featured_f1,
            "validation_problem_f1": val_problem_f1,
            "validation_loss": val_loss,
            "learning_rate": current_lr,
        })

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch + 1
            epochs_without_improvement = 0
            save_model(model, model_path, USE_PRETRAINED, USE_COLOUR)    # keep the best model so far
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                print(f"No improvement for {PATIENCE} epochs, stopping early.")
                break

        print(f"Best epoch: {best_epoch} with validation macro F1 {best_f1:.3f}")


        print("\nClassification Report:")

        for i, name in enumerate(CLASS_NAMES):
            tp = confusion[i, i].item()

            actual_total = confusion[i, :].sum().item()
            predicted_total = confusion[:, i].sum().item()

            precision = tp / predicted_total if predicted_total > 0 else 0
            recall = tp / actual_total if actual_total > 0 else 0

            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall > 0 else 0
            )

            print(
                f"{name}: "
                f"Precision={precision:.3f}, "
                f"Recall={recall:.3f}, "
                f"F1={f1:.3f}, "
                f"Support={actual_total}"
            )

    total_minutes = (time.time() - run_start) / 60
    print(f"Run finished: {datetime.now():%Y-%m-%d %H:%M:%S} (total {total_minutes:.1f} min)")

    # FR10
    print(f"Best epoch: {best_epoch} with validation macro F1 {best_f1:3f}")
    wandb.run.summary["best_epoch"] = best_epoch
    wandb.run.summary["best_val_macro_f1"] = best_f1
    wandb.finish()

if __name__ == "__main__":
    train_model()
