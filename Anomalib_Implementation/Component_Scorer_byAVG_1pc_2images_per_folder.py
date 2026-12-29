#From one folder apply model to component based on THRESHOLD and average score of both sides of component.
#Print score and no issue boolean for component.
THRESHOLD = 0.60 


from pathlib import Path
from anomalib.data import PredictDataset
from anomalib.engine import Engine
from anomalib.models import Patchcore

def average_score_from_folder(
    folder_path: str | Path,
    ckpt_path: str | Path,
    accelerator: str = "cpu",
) -> float:
    """
    Score both images in a folder with a trained PatchCore model
    and return the average anomaly score.
    """
    folder = Path(folder_path)
    images = sorted(
        p for p in folder.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    )
    if len(images) != 2:
        raise ValueError(f"Expected exactly 2 images in {folder}, found {len(images)}")

    # Minimal dataset that only contains the two images
    dataset = PredictDataset(
        path=folder,
        image_size=(640, 640),
    )

    model = Patchcore.load_from_checkpoint(str(ckpt_path))
    engine = Engine(accelerator=accelerator)

    predictions = engine.predict(
        model=model,
        dataset=dataset,
        ckpt_path=None,
    )

    scores = []
    for batch in predictions:
        # handle both dict and attribute style
        batch_scores = batch.get("pred_score") if isinstance(batch, dict) else getattr(batch, "pred_score", None)
        if batch_scores is None:
            raise RuntimeError("No pred_score found in prediction batch")
        scores.extend(float(s) for s in batch_scores)

    if len(scores) != 2:
        raise RuntimeError(f"Expected 2 scores, got {len(scores)}")

    return sum(scores) / 2.0

def apply_threshold(score: float) -> bool:
    """Take score and apply threshold to get bool passfail"""
    if score > THRESHOLD:
        return False
    else:
        return True

# Example
if __name__ == "__main__":
    avg = average_score_from_folder(
        folder_path="/path/to/component/folder",
        ckpt_path="/path/to/results/Patchcore/l_bracket/vXX/weights/lightning/model.ckpt",
    )
    print(f"Average score: {avg:.4f}")
    component_quality = apply_threshold(avg)
    print(f"Good? ", component_quality)