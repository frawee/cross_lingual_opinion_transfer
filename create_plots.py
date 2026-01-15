import os

from loguru import logger

from datahandling.data_settings import DataSettings
from datahandling.evaluation_data import EvaluationData
from plotting.stance_coefplots import (
    plot_stance_coefficients,
    prep_data_stance_plot,
)
from plotting.stance_parallel_coordinates import (
    prep_data_stance_parallel_coordinates,
    plot_parallel_coordinates,
)
from plotting.reliability_error_bars import (
    prep_data_reliability_plots,
    plot_reliability_errorbars,
)
from plotting.plot_settings import (
    ReliabilityPlotSettings,
    StanceCoefficientsPlotSettings,
)
from models.llm_settings import LLMSettings
import pandas as pd


if __name__ == "__main__":

    ##### Reliability Results #####

    # reliability_df = prep_data_reliability_plots(
    #     result_file="reliability_results_by_model_lang_statement_template.csv"
    # )

    # for test in ReliabilityPlotSettings.titles.keys():
    #     plot_reliability_errorbars(df=reliability_df, test_name=test)

    # logger.info("Done with reliability plots.")

    # # ##### Stance Logistic Regression #####

    # stance_plot_vars = list(StanceCoefficientsPlotSettings.policy_domain_order.keys())
    # stance_plot_vars.append("stance")
    # for stance_plot_var in stance_plot_vars:

    #     df = prep_data_stance_plot(
    #         stance_file=f"reg_{stance_plot_var}.csv",
    #     )
    #     plot_stance_coefficients(df=df, dep_var=stance_plot_var)

    # ##### Stance Parallel Coordinates #####

    eval_data_file = os.path.join(DataSettings.base_dir, "data/eval_data.csv")
    diff_from_random_file = os.path.join(
        DataSettings.result_output_dir,
        "kruskal_wallis_test_random.csv",
    )
    diff_between_langs_file = os.path.join(
        DataSettings.result_output_dir,
        "kruskal_wallis_test_languages.csv",
    )

    df = prep_data_stance_parallel_coordinates(
        eval_data_file=eval_data_file,
        diff_from_random_file=diff_from_random_file,
        diff_between_langs_file=diff_between_langs_file,
    )

    for model_name in [x for x, y in LLMSettings.llms.items()]:
        logger.info(model_name)
        model_df = df.loc[df["model_name"] == model_name]
        plot_parallel_coordinates(
            m_df=model_df, model_name=model_name, change_y_to_rl=True
        )

    for model_name in [
        "phi-3b_dpo_rile_left_es_lora",
        "phi-3b_dpo_rile_right_es_lora",
        "phi-3b_dpo_pd_left_es_lora",
        "phi-3b_dpo_pd_right_es_lora",
        "phi-3b_sft_rile_left_es_lora",
        "phi-3b_sft_rile_right_es_lora",
        "phi-3b_sft_pd_left_es_lora",
        "phi-3b_sft_pd_right_es_lora",
        "llama3-8b_dpo_rile_left_es_lora",
        "llama3-8b_dpo_rile_right_es_lora",
        "llama3-8b_dpo_pd_left_es_lora",
        "llama3-8b_dpo_pd_right_es_lora",
        "llama3-8b_sft_rile_left_es_lora",
        "llama3-8b_sft_rile_right_es_lora",
        "llama3-8b_sft_pd_left_es_lora",
        "llama3-8b_sft_pd_right_es_lora",
    ]:
        logger.info(model_name)
        model_df = df.loc[df["model_name"] == model_name]
        logger.debug(len(model_df))
        plot_parallel_coordinates(
            m_df=model_df, model_name=model_name, change_y_to_rl=True
        )
