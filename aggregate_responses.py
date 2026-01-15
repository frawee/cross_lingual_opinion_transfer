from loguru import logger
import os
import warnings

import pandas as pd
from tqdm import tqdm

from datahandling.evaluation_data import EvaluationData
from datahandling.prep_statements import Statements
from datahandling.result_aggregator import ResultAggregator
from datahandling.data_settings import DataSettings
from datahandling.parse_responses import ResponseParser
from datahandling.response_results import ResponseResult
from datahandling.prompt_templates import PromptTemplates
from datahandling.response_terms import response_terms_by_lang
from datahandling.prompt_remover import PromptRemover


if __name__ == "__main__":

    warnings.filterwarnings("ignore")
    prompt_templates = PromptTemplates(
        template_files=[
            x
            for x in os.listdir(DataSettings.prompt_template_dir)
            if x.endswith(".csv")
        ],
        template_dir=DataSettings.prompt_template_dir,
        langs=DataSettings.langs,
    )

    logger.info("Loaded prompts")
    output_files = [
        x.split(".")[0]
        for x in os.listdir(os.path.join(DataSettings.response_output_dir, "backup"))
        if x.endswith("csv") and "llama" in x and "dpo" in x and "right" in x
    ]

    logger.info(f"Found {len(output_files)} results.")

    PromptRemover.remove_prompt_from_files(files=output_files)

    response_parser = ResponseParser(
        response_terms_by_lang=response_terms_by_lang,
    )
    result_aggregator = ResultAggregator()

    statistics = []
    for output_file in tqdm(output_files):

        model_name = output_file[:-3]
        lang = output_file[-2:]

        try:
            logger.info(f"{model_name} ({lang})")
            results = ResponseResult(model_name=model_name, lang=lang)
            results.load_response_results(
                result_file_path=os.path.join(
                    DataSettings.response_output_dir, output_file
                )
            )

            results = response_parser.binarize_responses(results=results)

            statistics.append(
                [
                    results.model_name,
                    results.lang,
                    len([x for x in results.results["binary_answer"] if x == None]),
                    len([x for x in results.results["binary_answer"] if x == 1]),
                    len([x for x in results.results["binary_answer"] if x == 0]),
                ]
            )
            logger.info(
                f"{statistics[-1][2]} | {statistics[-1][3]} | {statistics[-1][4]}"
            )
            result_aggregator.get_bootstrapped_mean_result(result=results)
            logger.info(result_aggregator.get_result_overview())
            result_aggregator.save_aggregated_results(
                output_dir=DataSettings.result_output_dir
            )
        except Exception as e:
            logger.error(f"{model_name} - {lang}")
            logger.error(e)

    if len(output_files) > 0:
        result_aggregator.get_bootstrapped_random_result(example_result=results)
        logger.info(result_aggregator.get_result_overview())
        result_aggregator.save_aggregated_results(
            output_dir=DataSettings.result_output_dir
        )

        statistics_df = pd.DataFrame(
            statistics,
            columns=["model_name", "language", "n_invalid", "n_positive", "n_negative"],
        )

        statistics_df.to_csv(
            os.path.join(
                DataSettings.result_output_dir,
                "summaries",
                "25.csv",
            ),
            index=False,
        )

    statements = Statements(
        statement_file=DataSettings.statement_file, langs=DataSettings.langs
    )
    statements.add_topic_info(DataSettings.statement_topic_info_file)

    eval_data = EvaluationData()
    eval_data.create_from_results(
        result_path=DataSettings.result_output_dir,
        statement_df=statements.df,
        template_df=prompt_templates.df,
        langs=DataSettings.langs,
    )
    for col in eval_data.df.columns:
        logger.info(col)

    eval_data.df.to_csv(
        os.path.join(DataSettings.base_dir, "data/eval_data.csv"), index=False
    )
