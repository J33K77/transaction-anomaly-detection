from evaluation import comparison
from models import DEFAULTS, analyze
from visualization import bars, classes, curves, distribution, matrix, scatter


def test_charts(frame):
    results = analyze(frame, DEFAULTS)
    table = comparison(results)
    assert sum(distribution(frame.Amount, "Сумма").data[0].y) == len(frame)
    assert list(classes(frame).data[0].y) == [90, 10]
    for mode in [True, False]:
        assert len(curves(results, mode).data) == 2
        fig = scatter(next(iter(results.values())), mode)
        assert sum(len(trace.x) for trace in fig.data) == 20
    for _, row in table.iterrows():
        assert matrix(row).data[0].z[1][1] == row.TP
    for key in [None, "Обучение, с", "Прогноз, с"]:
        assert len(bars(table, key).data) == 2
