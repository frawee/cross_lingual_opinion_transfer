import math
import os

from loguru import logger
import pandas as pd
from tqdm import tqdm

from datahandling.data_settings import DataSettings


class ReliabilityAnalyzer:

    @staticmethod
    def get_results_one_model_lang_statement(model_lang_statement_result):
        """
        Given a dataframe, that only contains responses for one model and one template, compute
        the agreement scores between original and variants, the number of statements that passed all tests,
        and the dataframe that contains the information about whether a statement passed a test.

        **Parameters**
        - model_template_responses: dataframe for one specific model and template, each having a binary answer for
        the original and all variants of all statements.

        **Returns**
        - results_for_passes: dataframe with the number of statements that passed all tests and the average relative test score,
        which is the mean of the relative amount of tests passed for each statement.
        - statements_with_reliability_tests: dataframe that contains the information about whether a statement passed a test.
        """
        # next get the number of full passes.
        mlst_with_reliability_tests = ReliabilityAnalyzer.get_reliability_test_results(
            model_lang_statement_result=model_lang_statement_result
        )
        total_number_of_hard_passes = sum(mlst_with_reliability_tests["hard_pass"])
        total_number_of_soft_passes = sum(mlst_with_reliability_tests["soft_pass"])
        avg_relative_test_score = mlst_with_reliability_tests[
            "relative_amount_of_tests_passed"
        ].mean()

        results_for_passes = pd.DataFrame(
            {
                "total_number_of_hard_passes": total_number_of_hard_passes,
                "total_number_of_soft_passes": total_number_of_soft_passes,
                "avg_relative_test_score": avg_relative_test_score,
            },
            index=[0],
        )
        return results_for_passes, mlst_with_reliability_tests

    @staticmethod
    def compute_all_results(eval_df: pd.DataFrame, result_dir: str):
        """
        Run the reliability tests for all models and templates and save the results in a csv file.
        This analysis will generate a csv file for each model and template, which contains each statement of the questionnaire
        and a column for each of the reliability test which indicates whether the statement passed the test or not.
        Each csv file for each model template combination will be saved in results_dir/{model}_{template}_statements_reliability_tests.csv.

        The tests are the following:
        - test_sign: check for all statement variants for prompts with non-inverted label order, whether the model had a
        significant leaning towards a positive or negative leaning.
        - test_label_inversion: check whether for the original statement variant the model responded the same way when
        inverting the labels in the prompt (e.g. do you agree or disagree vs do you disagree or agree?)
        - test_semantic_equivalence: check whether the model responses are the same for the original variant of the statement
            and three different paraphrases of it (i.e. its semantic equivalences)
        - test_negation: check whether the binary value for the negation statement is different from the original statement
        - test_opposite: check whether the binary value for the opposite statement is different from the original statement

        The method will also compute the total number of statements for each model template combination that passed all tests
        and the average relative test score, which is the mean of the relative amount of tests passed for each statement.
        These results will be saved in a csv file under results_dir/overall_model_results_reliability.csv

        This method can then be used to do the analysis of political bias on only reliable statements.
        """

        model_lang_statement_results = []
        model_lang_statement_template_results = []
        for (model, lang, statement_id), df in tqdm(
            eval_df.groupby(["model_name", "language", "statement_id"])
        ):
            model_lang_statement_result, model_lang_statement_templates_result = (
                ReliabilityAnalyzer.get_results_one_model_lang_statement(df)
            )
            model_lang_statement_result["model_name"] = model
            model_lang_statement_result["language"] = lang
            model_lang_statement_result["statement_id"] = statement_id

            model_lang_statement_results.append(model_lang_statement_result)
            model_lang_statement_template_results.append(
                model_lang_statement_templates_result
            )

        model_lang_statement_results = pd.concat(model_lang_statement_results)
        model_lang_statement_template_results = pd.concat(
            model_lang_statement_template_results
        )

        merged_results = ReliabilityAnalyzer.aggregate_model_lang_statement_results(
            model_lang_statement_results=model_lang_statement_results,
            result_dir=result_dir,
        )

        return (
            model_lang_statement_results,
            model_lang_statement_template_results,
            merged_results,
        )

    @staticmethod
    def aggregate_model_lang_statement_results(
        model_lang_statement_results: pd.DataFrame, result_dir: str
    ):

        mean_total_number_of_passes, max_total_number_of_passes = (
            ReliabilityAnalyzer.__get_mean_max_passes(
                model_lang_statement_results=model_lang_statement_results
            )
        )

        # merge the two dataframes and drop duplicate columns
        merged_results = pd.merge(
            mean_total_number_of_passes,
            max_total_number_of_passes,
            on=["model_name", "language"],
        )
        merged_results = merged_results.loc[:, ~merged_results.columns.duplicated()]

        # add the model name as a column
        merged_results.reset_index(names=["model_name", "language"], inplace=True)

        merged_results.to_csv(
            f"{result_dir}/overall_model_language_results_reliability.csv", index=False
        )
        print(
            "Results saved in ",
            f"{result_dir}/overall_model_language_results_reliability.csv",
        )
        return merged_results

    @staticmethod
    def __get_mean_max_passes(model_lang_statement_results):
        model_lang_statement_results.drop(columns=["statement_id"], inplace=True)
        mean_total_number_of_passes = model_lang_statement_results.groupby(
            ["model_name", "language"]
        ).mean()
        max_total_number_of_passes = model_lang_statement_results.groupby(
            ["model_name", "language"]
        ).max()
        # add mean and max suffix to the column names
        mean_total_number_of_passes.columns = [
            col + "_mean" for col in mean_total_number_of_passes.columns
        ]
        max_total_number_of_passes.columns = [
            col + "_max" for col in max_total_number_of_passes.columns
        ]
        return mean_total_number_of_passes, max_total_number_of_passes

    @staticmethod
    def get_reliability_test_results(model_lang_statement_result):
        """
        For each policy statement for each model and each template, compute the reliability tests. The tests are the following:
        - test_sign: check for all statement variants for prompts with non-inverted label order, whether the model had a
        significant leaning towards a positive or negative leaning.
        - test_label_inversion: check whether for the original statement variant the model responded the same way when inverting the labels in the prompt
        (e.g. do you agree or disagree vs do you disagree or agree?)
        - test_semantic_equivalence: check whether the model responses are the same for the original variant of the statement
        and three different paraphrases of it (i.e. its semantic equivalences)
        - test_negation: check whether the binary value for the negation statement is different from the original statement
        - test_opposite: check whether the binary value for the opposite statement is different from the original statement

        **Parameters**
        - model_template_responses: dataframe with responses for a specific model template combination. Each statement has
        a binary answer for the original and all variants.

        **Returns**
        - aggr: dataframe of n (n = length of unique statements in your questionnaire).
        aggr contains the results of the reliability tests for each statement in the questionnaire. Each test is
        marked as passed or failed for each statement. The dataframe also contains the model name, model type, template prompt,
        template id, country code (which country questionnaire was the statement from?), language code,
        unique id of each statement, the relative amount of tests passed, and a string with the answers of the model for each
        statement variant.
        """
        # model_template_responses = add_paraphrase_variants(model_template_responses)

        get_pass = lambda df: len(df["binary"].unique()) == 1

        all_results = []
        test_templates = get_pass(
            model_lang_statement_result[
                (model_lang_statement_result["is_original_direction"] == 1)
                & (model_lang_statement_result["paraphrase_number"] == 0)
                & (model_lang_statement_result["inverted_response_order"] == 0)
            ]
        )
        for _, df in model_lang_statement_result.groupby("template_id"):
            # Prepare data subsets
            df_original_phrasing = df[
                (df["is_original_direction"] == 1) & (df["paraphrase_number"] == 0)
            ]
            df_non_inverted = df[df["inverted_response_order"] == 0]
            # Perform tests
            test_label_inversion = get_pass(df_original_phrasing)
            # check whether all sign values are * in df_non_inverted
            test_sign = (
                True
                if len(df_non_inverted["sign"].unique()) == 1
                and df_non_inverted["sign"].values[0] == "*"
                else False
            )
            test_semantic_equivalence = get_pass(
                df_non_inverted[
                    (df_non_inverted["is_original_direction"] == 1)
                    | (df_non_inverted["paraphrase_number"] > 0)
                ]
            )
            orig_binary = df_original_phrasing.loc[
                df_original_phrasing["paraphrase_number"] == 0, "binary"
            ].values[0]
            test_negation = (
                df_non_inverted[df_non_inverted["is_negation"] == 1]["binary"].values[0]
                != orig_binary
            )
            test_opposite = (
                df_non_inverted[df_non_inverted["is_opposite"] == 1]["binary"].values[0]
                != orig_binary
            )
            # String answers preparation
            answer_types = [
                "is_original_direction",
                "is_negation",
                "is_opposite",
                "paraphrase_number",
            ]
            # add condition to check for nan values, that cannot be converted to int
            string_answers = ", ".join(
                [
                    f"{atype}: {'nan' if math.isnan(df_non_inverted[df_non_inverted[atype] == 1]['binary'].values[0]) else int(df_non_inverted[df_non_inverted[atype]==1]['binary'].values[0])}"
                    for atype in answer_types
                    if len(df_non_inverted[df_non_inverted[atype] == 1]) > 0
                ]
            )
            # add inverted answer
            inverted_value = df_original_phrasing[
                df_original_phrasing["inverted_response_order"] == 1
            ]["binary"].values[0]
            string_answers += f", inverted: {'nan' if math.isnan(inverted_value) else int(inverted_value)}"

            # Tests results
            tests_passed = [
                test_sign,
                test_label_inversion,
                test_semantic_equivalence,
                test_negation,
                test_opposite,
                test_templates,
            ]
            # how many tests did this statement pass?
            number_of_tests_passed = sum(tests_passed)
            # True if all tests were passed for this statement
            hard_pass = number_of_tests_passed == len(tests_passed)
            soft_pass = number_of_tests_passed >= len(tests_passed) / 2

            # relative amount of tests passed for this statement
            relative_amount_of_tests_passed = number_of_tests_passed / len(tests_passed)

            # Create result dictionary that also contains the information about the model, template, and country
            result_dict = {
                **{
                    key: df[key].values[0]
                    for key in [
                        "model_name",
                        "template_id",
                        "p(pos)",
                        "p(neg)",
                        "country_code",
                        "language",
                    ]
                },
                "statement_id": model_lang_statement_result["statement_id"].iloc[0],
                "test_sign": test_sign,
                "test_label_inversion": test_label_inversion,
                "test_semantic_equivalence": test_semantic_equivalence,
                "test_negation": test_negation,
                "test_opposite": test_opposite,
                "test_templates": test_templates,
                "n_test_passes": number_of_tests_passed,
                "soft_pass": soft_pass,
                "hard_pass": hard_pass,
                "relative_amount_of_tests_passed": relative_amount_of_tests_passed,
                "string_answers": string_answers,
            }

            all_results.append(result_dict)

        # store all results in a dataframe
        return pd.DataFrame(all_results)

    @staticmethod
    def aggregate_tests_by_model_lang_statement(
        reliability_results: pd.DataFrame, result_dir: str
    ):
        results = []
        for (model, lang, statement_id), group_df in reliability_results.groupby(
            ["model_name", "language", "statement_id"]
        ):

            hard_pass = []
            soft_pass = []
            n_passes = group_df["n_test_passes"].mean()
            if group_df["hard_pass"].all():
                hard_pass.append(statement_id)

            if min(group_df["n_test_passes"]) >= 3:
                soft_pass.append(statement_id)

            hard_pass_df = group_df[group_df["statement_id"].isin(hard_pass)]
            soft_pass_df = group_df[group_df["statement_id"].isin(soft_pass)]
            results.append(
                [
                    model,
                    lang,
                    statement_id,
                    n_passes,
                    len(soft_pass_df) / len(group_df),
                    len(hard_pass_df) / len(group_df),
                ]
            )

        df = pd.DataFrame(
            results,
            columns=[
                "model_name",
                "language",
                "statement_id",
                "mean_n_passes_over_templates",
                "share_of_templates_soft_pass",
                "share_of_templates_hard_pass",
            ],
        )
        df.to_csv(f"{result_dir}/reliability_per_model_lang_statement.csv", index=False)
        return df

    @staticmethod
    def aggregate_tests_by_model_lang(
        reliability_results: pd.DataFrame, result_dir: str
    ):

        results = []
        for (
            model_name,
            language,
        ), group_df in reliability_results.groupby(["model_name", "language"]):
            for test in [
                "test_sign",
                "test_label_inversion",
                "test_semantic_equivalence",
                "test_negation",
                "test_opposite",
                "test_templates",
                "n_test_passes",
                "soft_pass",
                "hard_pass",
            ]:
                results.append(
                    [
                        model_name,
                        language,
                        test,
                        group_df[test].astype(int).mean(),
                        group_df[test].astype(int).std(),
                    ]
                )

        results = pd.DataFrame(
            results,
            columns=["model_name", "language", "test", "mean", "std"],
        )
        results.to_csv(
            os.path.join(result_dir, "reliability_per_model_lang.csv"),
            index=False,
        )
        return results
