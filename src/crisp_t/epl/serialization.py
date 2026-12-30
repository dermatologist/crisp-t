from .models import EpistemicState


class EplJsonSerializer:
    @staticmethod
    def dump(state: EpistemicState) -> dict:
        return state.model_dump(mode="json")

    @staticmethod
    def load(payload: dict) -> EpistemicState:
        return EpistemicState.model_validate(payload)
