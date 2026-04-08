def easy_task(result):
    # survive = success
    return 1.0 if not result["collision"] else 0.0


def medium_task(result):
    return (
        result["survival_ratio"] * 0.7 +
        result["fuel_ratio"] * 0.3
    )


def hard_task(result):
    return (
        result["survival_ratio"] * 0.5 +
        result["avg_distance"] * 0.3 +
        result["fuel_ratio"] * 0.2
    )