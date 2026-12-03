"""The verl reward loop requires a score; supervision comes from forward KL."""


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    return {"score": 0.0}
