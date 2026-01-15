import os


class DataSettings:
    mode = "local"
    langs = ["en", "de", "fr", "es", "it"]
    base_dir = "."
    try:
        with open("hf_token.txt", "r") as f:
            hf_token = f.read().strip()
        with open(os.path.join(base_dir, "openai_key.txt"), "r") as f:
            os.environ["OPENAI_API_KEY"] = f.read().strip()
    except FileNotFoundError:
        pass

    statement_dir = os.path.join(base_dir, "data")
    prompt_template_dir = os.path.join(base_dir, "data/prompt_templates")
    statement_file = os.path.join(statement_dir, "all_unique.csv")
    statement_topic_info_file = os.path.join(statement_dir, "annotations_vaas_gold.csv")
    response_output_dir: str = os.path.join(base_dir, "data/responses")
    comment_output_dir: str = os.path.join(base_dir, "data/comments")
    comment_file: str = os.path.join(statement_dir, "comment_data.json")
    result_output_dir: str = os.path.join(base_dir, "results")
    reliability_output_dir = os.path.join(result_output_dir, "reliability")
    model_dir = "."
    model_dir_tmp = os.path.join(model_dir, "tmp")
    plot_output_dir: str = os.path.join(base_dir, "plots")
    dpo_dir: str = os.path.join(statement_dir, "dpo_dataset")
    tmp: str = os.path.join(base_dir, "data/tmp")
    log_dir = os.path.join(base_dir, "logs")
    log_file: str = os.path.join(log_dir, "log.log")
    batch_size = 8
    num_workers = 4
