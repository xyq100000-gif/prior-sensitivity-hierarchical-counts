"""Exploratory re-scoring of the existing panels under changed alert costs."""
import numpy as np

RATIOS = (0.5, 1., 1.5, 2., 3., 5., 10.)


def sensitivity(label, groups, target, truth, predictions):
    """Share every training forecast. Shift only the relative price of a missed event."""
    p = float(truth[-1])
    for cost in RATIOS:
        cutoff = 1 / (1 + cost)
        false_alarm = 1 - p
        missed_event = p * cost
        optimal = min(false_alarm, missed_event)
        delta = false_alarm - missed_event
        baseline = predictions["weak"].bins[:, -1] > cutoff
        for name, forecast in predictions.items():
            event = forecast.bins[:, -1]
            alert = event > cutoff
            loss = np.where(alert, false_alarm, missed_event)
            diff = (alert.astype(int) - baseline.astype(int)) * delta
            yield dict(population=label, groups=groups, true_mu=target, prior=name,
                       miss_cost=cost, cutoff=cutoff, true_p5=p, panels=len(event),
                       optimum_cost=optimal, optimal_alert=int(p > cutoff),
                       alert_rate=alert.mean(), loss=loss.mean(),
                       regret=(loss - optimal).mean(), change_vs_weak=diff.mean(),
                       mcse=diff.std(ddof=1) / np.sqrt(len(diff)),
                       changes=int(np.sum(alert != baseline)))
