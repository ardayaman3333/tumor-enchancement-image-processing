"""Three example views of the Module 4 panel, saved as PNG in results/ (prompt 6, step 4).

Usage: python -m scripts.make_panel_examples

The figures are produced by the same functions the live panel uses (interface.render and
interface.build_figure); the metric table of the panel is printed under each figure title.
"""
from __future__ import annotations

from scripts import common as C
from src import data, interface, pipeline


def example_cfgs() -> list[tuple[str, str, dict]]:
    """(tumor type of the example slice, description, cfg) for the three screenshots."""
    tuned = pipeline.load_best_params(C.RESULTS)
    only_clahe = pipeline.make_cfg(tuned, False, True, False)
    only_clahe["m2"].update(method="clahe", params={"clip_limit": 3, "tile_grid": 8})
    nlm_tophat = pipeline.make_cfg(tuned, True, False, True)
    nlm_tophat["m1"].update(method="nlm", params={"h": 0.035, "patch_size": 5, "patch_distance": 5})
    nlm_tophat["m3"].update(method="tophat", params={"se_radius": 15})
    return [("meningioma", "tuned pipeline", tuned),
            ("glioma", "CLAHE only", only_clahe),
            ("pituitary", "NLM + top-hat", nlm_tophat)]


def main() -> list:
    examples = C.example_ids()
    recs = C.records_by_id(examples.values())
    paths = []
    for k, (tumor_type, _, cfg) in enumerate(example_cfgs(), start=1):
        rec = recs[examples[tumor_type]]
        result = interface.render(rec, cfg)
        line = "   ".join(f"{name}: {v['original']:.3f} -> {v['processed']:.3f}"
                          for name, v in result["metrics"].items())
        title = (f"slice {rec['id']} ({data.LABEL_NAMES[rec['label']]}): {interface.describe_cfg(cfg)}\n"
                 f"{line}")
        fig = interface.build_figure(result, title)
        paths.append(interface.save_view(fig, C.RESULTS, f"panel_example_{k}.png"))
    return paths


if __name__ == "__main__":
    for p in main():
        print("wrote", p)
