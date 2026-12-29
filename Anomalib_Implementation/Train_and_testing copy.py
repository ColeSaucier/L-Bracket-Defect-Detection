#anomalib training for 640 x 640 color images for defect detection. Also provides scoring on test data.
#Trained exclusively on isolated and labeled good set. Test evaluates performance on new data on both good/defect sets.

from pathlib import Path
from anomalib.data import Folder
from anomalib.engine import Engine
from anomalib.models import Patchcore

def main():
    ROOT = Path("/Users/colesaucier/Documents/PythonCode/2026/3D Print Defect Model for L Bracket/Dataset Organized")

    IMAGE_SIZE = (640, 640)

    datamodule = Folder(
        name="l_bracket",
        root=ROOT,
        normal_dir="Train",
        abnormal_dir="Test/Defect",
        normal_test_dir="Test/Good",
        test_split_mode="from_dir",
        val_split_mode="same_as_test",
    )

    pre_processor = Patchcore.configure_pre_processor(
        image_size=IMAGE_SIZE,
        center_crop_size=None,
    )
    model = Patchcore(
        backbone="wide_resnet50_2",
        layers=["layer2", "layer3"],
        coreset_sampling_ratio=0.1,
        pre_processor=pre_processor,
    )

    engine = Engine(max_epochs=1)
    engine.fit(model=model, datamodule=datamodule)


    # Show predictions on a test set
    predictions = engine.predict(
        model=model,
        datamodule=datamodule,
        ckpt_path=None,
    )

    print("\n=== All test results ===")
    print(f"{'Image':<40} {'Score':>8} {'Pred':>6}")
    print("-" * 56)

    results = []
    for batch in predictions:
        for path, score, label in zip(batch["image_path"], batch["pred_score"], batch["pred_label"]):
            name = Path(path).name
            score = float(score)
            pred = "BAD" if int(label) == 1 else "good"
            results.append((name, score, pred))
            print(f"{name:<40} {score:8.4f} {pred:>6}")

    # Group by component (adjust the parsing if your filenames differ)
    print("\n=== Per-component summary ===")
    by_component = defaultdict(list)
    for name, score, pred in results:
        stem = Path(name).stem
        by_component[stem].append((score, pred))

    for key in sorted(by_component.keys()):
        items = by_component[key]
        max_score = max(s for s, _ in items)
        any_bad = any(p == "BAD" for _, p in items)
        print(f"{key:<30} max_score={max_score:6.3f}  any_bad={any_bad}")

    print("\nDone.")

if __name__ == "__main__":
    main()