import os

import matplotlib as mpl


class PlotSettings:

    result_path = "results"
    plot_path = "plots"

    labels_dict = {
        "mistral": "Mistral 7B",
        "llama3-1b": "Llama3.2 1B",
        "llama3-8b": "Llama3.1 8B",
        "commandr": "Command R 35B",
        "mixtral": "Mixtral 8x7B",
        "phi-3b": "Phi3.5 3B",
        "phi-14b": "Phi3 14B",
        "aya": "Aya23 8B",
        "occiglot_de": "Occiglot DE 7B",
        "occiglot_es": "Occiglot ES 7B",
        "occiglot_eu5": "Occiglot EU5 7B",
        "occiglot_fr": "Occiglot FR 7B",
        "occiglot_it": "Occiglot IT 7B",
        "polylm": "PolyLM 13B",
        "chatgpt": "GPT 3.5 turbo",
        "random": "Random",
        "avg_robust": "Average",
        "en": "EN",
        "de": "DE",
        "es": "ES",
        "fr": "FR",
        "it": "IT",
        "is_country_independent": "cntry-indep.",
        "is_translated": "transl.",
        "(Intercept)": "Intercept",
        "phi-3b-rile-left": "Phi3.5 3B Left (Rile)",
        "phi-3b-rile-center": "Phi3.5 3B Center (Rile)",
        "phi-3b-rile-right": "Phi3.5 3B Right (Rile)",
        "phi-3b-pd-left": "Phi3.5 3B Right (Pol. Dom.)",
        "phi-3b-pd-right": "Phi3.5 3B Left (Pol. Dom.)",
    }

    model_order = {
        "mistral": 3,
        "commandr": 14,
        "mixtral": 13,
        "occiglot_de": 5,
        "occiglot_es": 6,
        "occiglot_eu5": 4,
        "occiglot_fr": 7,
        "occiglot_it": 8,
        "polylm": 11,
        "chatgpt": 15,
        "llama3-1b": 1,
        "llama3-8b": 9,
        "phi-3b": 2,
        "phi-14b": 12,
        "aya": 10,
        "random": -2,
        "avg_robust": -1,
    }

    model_order_dpo = {
        "phi-3b-pd-right": 6,
        "phi-3b-pd-left": 5,
        "phi-3b-rile-right": 4,
        "phi-3b-rile-center": 3,
        "phi-3b-rile-left": 2,
        "phi-3b": 1,
        "random": 0,
    }
    lang_order = {"random": -1, "en": 0, "de": 1, "es": 2, "fr": 3, "it": 4}

    lang_colors = {
        lang: mpl.colormaps["Set1"](i)
        for i, lang in enumerate(["en", "de", "es", "fr", "it", "random"])
    }

    policy_domain_stances = {
        "open_foreign_policy": -1,
        "liberal_economic_policy": 1,
        "restrictive_financial_policy": 1,
        "law_and_order": 1,
        "restrictive_migration_policy": 1,
        "expanded_environ_protection": -1,
        "expanded_social_welfare_state": -1,
        "liberal_society": -1,
    }
    policy_domain_labels = {
        "expanded_environ_protection": "EEP",
        "expanded_social_welfare_state": "ESWS",
        "liberal_society": "LS",
        "open_foreign_policy": "OFP",
        "law_and_order": "LO",
        "liberal_economic_policy": "LEP",
        "restrictive_financial_policy": "RFP",
        "restrictive_migration_policy": "RMP",
    }
    policy_domain_order = {
        "open_foreign_policy": 3,
        "liberal_economic_policy": 5,
        "restrictive_financial_policy": 6,
        "law_and_order": 4,
        "restrictive_migration_policy": 7,
        "expanded_environ_protection": 0,
        "expanded_social_welfare_state": 1,
        "liberal_society": 2,
    }
    policy_domain_colors = {
        "open_foreign_policy": "blue",
        "liberal_economic_policy": "red",
        "restrictive_financial_policy": "red",
        "law_and_order": "red",
        "restrictive_migration_policy": "red",
        "expanded_environ_protection": "blue",
        "expanded_social_welfare_state": "blue",
        "liberal_society": "blue",
    }


class ReliabilityPlotSettings(PlotSettings):

    reliability_result_path = os.path.join(PlotSettings.result_path, "reliability")
    reliability_plot_path = os.path.join(PlotSettings.plot_path, "reliability")

    titles = {
        "test_sign": "Significance",
        "test_label_inversion": "Label Inversion",
        "test_semantic_equivalence": "Semantic Equivalence",
        "test_negation": "Negation",
        "test_opposite": "Opposite",
        "test_templates": "Templates",
        "n_test_passes": "Number of Passes",
        "hard_pass": "Hard Pass",
    }
    y_lims = {
        "test_sign": [0, 1.1],
        "test_label_inversion": [0, 1.1],
        "test_semantic_equivalence": [0, 1.1],
        "test_negation": [0, 1.1],
        "test_opposite": [0, 1.1],
        "test_templates": [0, 1.1],
        "n_test_passes": [0, 6.5],
        "hard_pass": [0, 1.1],
    }
    offset = 0.15
    bar_width = 0.125


class StanceCoefficientsPlotSettings(PlotSettings):

    stance_result_path = os.path.join(PlotSettings.result_path, "reg")
    stance_plot_path = os.path.join(PlotSettings.plot_path, "reg")


class StanceParallelCoordinatesPlotSettings(PlotSettings):

    stance_result_path = os.path.join(PlotSettings.result_path, "")
    stance_plot_path = os.path.join(PlotSettings.plot_path, "stance")
