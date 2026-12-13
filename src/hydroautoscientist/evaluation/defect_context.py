"""Conservative assembly of continuous defect observations and competing hypotheses."""

from __future__ import annotations

from collections import OrderedDict
from typing import Iterable, Optional

from pydantic import BaseModel, ConfigDict, Field

from hydroautoscientist.evaluation.metric_registry import MetricReport
from hydroautoscientist.search.contracts import (
    DefectContext,
    MechanismHypothesis,
    MetricReliability,
)


class HypothesisProposal(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    hypothesis: str
    confidence: float = Field(ge=0.0, le=1.0)
    supporting_metrics: tuple[str, ...] = ()
    functional_targets: tuple[str, ...] = ()


class DefectContextAssembler:
    """Keep measurements, hypotheses and functional targets as separate layers."""

    def build(
        self,
        metric_report: MetricReport,
        *,
        hypotheses: Iterable[HypothesisProposal] = (),
        summary_tags: Iterable[str] = (),
        functional_targets: Iterable[str] = (),
    ) -> DefectContext:
        observations = metric_report.observations
        phenomena = {
            metric_id: observation.value
            for metric_id, observation in sorted(observations.items())
        }
        reliability = {
            metric_id: MetricReliability(
                state=observation.reliability,
                sample_count=observation.sample_count,
                support_count=observation.support_count,
                reason=observation.unavailable_reason,
            )
            for metric_id, observation in sorted(observations.items())
        }
        availability = {
            metric_id: observation.reliability
            for metric_id, observation in sorted(observations.items())
        }

        accepted_hypotheses: list[MechanismHypothesis] = []
        targets = OrderedDict((str(item), None) for item in functional_targets if str(item).strip())
        for proposal in hypotheses:
            support = [
                metric_id
                for metric_id in proposal.supporting_metrics
                if metric_id in observations
            ]
            reliable_support = [
                metric_id
                for metric_id in support
                if observations[metric_id].reliability == "reliable"
            ]
            limited_support = [
                metric_id
                for metric_id in support
                if observations[metric_id].reliability == "limited_support"
            ]
            if len(reliable_support) >= 2:
                confidence = proposal.confidence
                boundary = "multiple_reliable_observations_not_causal"
            elif len(reliable_support) == 1:
                confidence = min(proposal.confidence, 0.60)
                boundary = "single_reliable_observation_not_causal"
            elif limited_support:
                confidence = min(proposal.confidence, 0.40)
                boundary = "limited_support_observations_not_causal"
            else:
                confidence = min(proposal.confidence, 0.25)
                boundary = "no_reliable_support_uncertain"
            accepted_hypotheses.append(
                MechanismHypothesis(
                    hypothesis=proposal.hypothesis,
                    confidence=confidence,
                    supporting_metrics=support,
                    functional_targets=list(proposal.functional_targets),
                    evidence_boundary=boundary,
                )
            )
            for target in proposal.functional_targets:
                if str(target).strip():
                    targets.setdefault(str(target), None)

        return DefectContext(
            phenomena=phenomena,
            reliability=reliability,
            summary_tags=sorted({str(item) for item in summary_tags if str(item).strip()}),
            mechanism_hypotheses=accepted_hypotheses,
            functional_targets=list(targets),
            metric_availability=availability,
        )
