"""Algorithm-owned algorithm. Implement typed methods; core owns staging and publication."""

from pathlib import Path

from meds_algorithm import AlgorithmRepository, PayloadMetadata
from meds_algorithm import FinetuneAlgorithm
from meds_algorithm import ProbeAlgorithm
from meds_algorithm.requests import PreprocessDataRequest
from meds_algorithm.requests import PretrainRequest
from meds_algorithm.requests import TrainFinetuneRequest
from meds_algorithm.requests import PredictFinetuneRequest
from meds_algorithm.requests import InferEmbeddingsRequest
from meds_algorithm.requests import TrainProbeRequest
from meds_algorithm.requests import PredictProbeRequest

from .config import MOTORConfig


class MOTOR(FinetuneAlgorithm, ProbeAlgorithm):
    name = "motor"
    config_type = MOTORConfig

    # Extend validate_inputs(request) for payload/vocabulary compatibility. Call super() unless
    # explicitly documenting support for compatible external algorithms or different configurations.

    def preprocess_data(self, request: PreprocessDataRequest) -> PayloadMetadata:
        """Write payload into request.output.directory; return its format and version."""
        raise NotImplementedError("Implement MOTOR.preprocess_data")



    def pretrain(self, request: PretrainRequest) -> PayloadMetadata:
        """Write payload into request.output.directory; return its format and version."""
        raise NotImplementedError("Implement MOTOR.pretrain")

    def train_finetune(self, request: TrainFinetuneRequest) -> PayloadMetadata:
        """Write payload into request.output.directory; return its format and version."""
        raise NotImplementedError("Implement MOTOR.train_finetune")

    def predict_finetune(self, request: PredictFinetuneRequest) -> PayloadMetadata:
        """Write payload into request.output.directory; return its format and version."""
        raise NotImplementedError("Implement MOTOR.predict_finetune")

    def infer_embeddings(self, request: InferEmbeddingsRequest) -> PayloadMetadata:
        """Write payload into request.output.directory; return its format and version."""
        raise NotImplementedError("Implement MOTOR.infer_embeddings")

    def train_probe(self, request: TrainProbeRequest) -> PayloadMetadata:
        """Write payload into request.output.directory; return its format and version."""
        raise NotImplementedError("Implement MOTOR.train_probe")

    def predict_probe(self, request: PredictProbeRequest) -> PayloadMetadata:
        """Write payload into request.output.directory; return its format and version."""
        raise NotImplementedError("Implement MOTOR.predict_probe")






# Declarative implementation/completion metadata, never fitted algorithms or mutable runtime state.
IMPLEMENTATIONS = {
    "finetune": MOTOR,
    "probe": MOTOR,
}
PROFILES = tuple(IMPLEMENTATIONS)
STUB_PROFILES = set(PROFILES)


def create_repository():
    return AlgorithmRepository(IMPLEMENTATIONS, repo=Path(__file__).resolve().parents[2])
