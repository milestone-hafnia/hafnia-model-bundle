"""Names that other Hafnia repositories import from this library: the trainer package that converts and benchmarks
models and the trainers that write bundles. Moving or renaming one breaks them at import time, so it has to be a
deliberate decision: change this list in the same pull request and tell the other repositories.

The user interface is 'ModelBundle' and 'GraphInferenceModel', imported from 'hafnia_model_bundle'.
"""

import importlib
from typing import List, Optional, Tuple

import pytest

# (module, names imported from it, package the module needs, if it is an optional extra)
PUBLIC_IMPORTS: List[Tuple[str, List[str], Optional[str]]] = [
    ("hafnia_model_bundle", ["GraphInferenceModel", "ModelBundle"], None),
    ("hafnia_model_bundle.core", ["INPUT_KEY", "AlignPredictionClasses", "load_graph"], None),
    ("hafnia_model_bundle.core.convert", ["TARGET_ONNX"], None),
    ("hafnia_model_bundle.core.definitions", ["ONNX_NETWORK_TYPE", "NetworkDefinition"], None),
    ("hafnia_model_bundle.core.model_bundle", ["MODEL_INFO_FORMAT_VERSION"], None),
    ("hafnia_model_bundle.exporters.rfdetr_detection", ["create_rfdetr_detection_bundle"], "rfdetr"),
    (
        "hafnia_model_bundle.exporters.trainer_archive",
        ["create_bundle_from_trainer_archive", "is_trainer_archive"],
        "torch",
    ),
    ("hafnia_model_bundle.openvino.convert", ["RECOMMENDED_CALIBRATION_SAMPLES", "QuantizationPreset"], "openvino"),
    ("hafnia_model_bundle.torch.onnx_export", ["DEFAULT_OPSET_VERSION"], "torch"),
]


@pytest.mark.parametrize(("module", "names", "required_package"), PUBLIC_IMPORTS, ids=[p[0] for p in PUBLIC_IMPORTS])
def test_names_other_repositories_import(module, names, required_package):
    if required_package is not None:
        pytest.importorskip(required_package)
    imported = importlib.import_module(module)
    missing = [name for name in names if not hasattr(imported, name)]
    assert not missing, f"'{module}' no longer provides {missing}, which other Hafnia repositories import"
