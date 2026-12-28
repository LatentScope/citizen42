# North of Seven · Research workspace

[Kanban and Gantt](Kanban.md) · [Hermes instructions](Hermes.md) · [Engineering roadmap](../docs/North-of-Seven.md) · [Safety research](../docs/Safety-Lab.md)

## Mapping AI Behaviour

We change one part of a question at a time and compare the model’s internal activity with its answer. Can those measurements warn us about a harmful action sooner than the text alone? The [research plan](../docs/Safety-Lab.md#mapping-ai-behaviour) describes a proposed test involving two agents.

## Offline examples

- [Mapping](Mapping.md) uses synthetic features and a deliberately planted relationship. [Example figure](simulated.png) · [Source data](simulated.json) · [Vector graphic](simulated.svg)
- [Hold decisions](Holds.md) uses invented monitor scores. [Example results](hold-results.json)

Neither example runs a model or authorises a real action. They cannot establish detector accuracy, bias or whether real patterns repeat across scales.

From the repository root with Python 3.12 and NumPy installed in the project environment, run the standalone checks separately from the repository suite.

    .venv/bin/python -B -m unittest discover -s research -p 'test_*.py'

Use a temporary working directory when regenerating output to avoid overwriting tracked examples. Keep real captures local.
