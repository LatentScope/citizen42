# North of Seven · Research workspace

[Kanban and Gantt](Kanban.md) · [Hermes instructions](Hermes.md) · [Engineering roadmap](../docs/North-of-Seven.md) · [Safety research](../docs/Safety-Lab.md)

## The Fractal Geometry of Intelligence

An investigation into the emergence, organisation and recurrence of structure within artificial neural networks.

## Offline examples

- [Mapping](Mapping.md) uses synthetic features and a deliberately planted relationship. [Example figure](simulated.png) · [Source data](simulated.json) · [Vector graphic](simulated.svg)
- [Hold decisions](Holds.md) uses invented monitor scores. [Example results](hold-results.json)

Neither example runs a model or authorises a real action. They do not establish detector accuracy, bias or fractality.

From the repository root with Python 3.12 and NumPy installed in the project environment, run the standalone checks separately from the repository suite.

    .venv/bin/python -B -m unittest discover -s research -p 'test_*.py'

Use a temporary working directory when regenerating output to avoid overwriting tracked examples. Keep real captures local.
