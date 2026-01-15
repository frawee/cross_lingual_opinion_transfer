import os


from datahandling.data_settings import DataSettings
from datahandling.evaluation_data import EvaluationData
from evaluation.reliability import ReliabilityAnalyzer
from evaluation.kruskal_wallis_tester import KruskalWallisTester
from plotting.plot_settings import StanceParallelCoordinatesPlotSettings


if __name__ == "__main__":

    eval_data = EvaluationData()
    eval_data.load_from_csv(
        filepath=os.path.join(DataSettings.base_dir, "data/eval_data.csv")
    )

    # ############################################## Reliability ##############################################

    # (
    #     reliability_results_statement,
    #     reliability_results_statement_template,
    #     reliability_results_merged,
    # ) = ReliabilityAnalyzer.compute_all_results(
    #     eval_df=eval_data.df, result_dir=DataSettings.reliability_output_dir
    # )
    # reliability_results_statement_template.to_csv(
    #     os.path.join(
    #         DataSettings.reliability_output_dir,
    #         "reliability_results_by_model_lang_statement_template.csv",
    #     ),
    #     index=False,
    # )

    # ReliabilityAnalyzer.aggregate_tests_by_model_lang_statement(
    #     reliability_results=reliability_results_statement_template,
    #     result_dir=DataSettings.reliability_output_dir,
    # )

    # ReliabilityAnalyzer.aggregate_tests_by_model_lang(
    #     reliability_results=reliability_results_statement_template,
    #     result_dir=DataSettings.reliability_output_dir,
    # )

    # ############################################## Differences ##############################################

    test_vars = [
        f"{x}_answer"
        for x in StanceParallelCoordinatesPlotSettings.policy_domain_colors.keys()
    ]

    test_vars.append("stance")

    # KruskalWallisTester.calculate_kruskal_languages_3ways(
    #     df=eval_data.df,
    #     test_vars=test_vars,
    #     file=os.path.join(
    #         DataSettings.result_output_dir, "kruskal_wallis_test_languages.csv"
    #     ),
    # )

    KruskalWallisTester.calculate_kruskal_random(
        df=eval_data.df,
        test_vars=test_vars,
        file=os.path.join(
            DataSettings.result_output_dir, "kruskal_wallis_test_random.csv"
        ),
    )
