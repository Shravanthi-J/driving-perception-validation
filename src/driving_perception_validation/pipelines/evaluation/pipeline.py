"""
This is a boilerplate pipeline 'evaluation'
generated using Kedro 1.7.0
"""

from kedro.pipeline import Node, Pipeline, node  # noqa
from .nodes import sliced_evaluation


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline([
        node(
                func=sliced_evaluation,
                inputs=["images_manifest", "params:inference", "params:training", "params:evaluation"],
                outputs="sliced_metrics",
                name="sliced_evaluation",
        )
    ])
