import os

from loguru import logger

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import pandas as pd

from models.llm_settings import LLMSettings
from plotting.plot_settings import ReliabilityPlotSettings


def prep_data_reliability_plots(result_file: str):
    file_path = os.path.join(
        ReliabilityPlotSettings.reliability_result_path, result_file
    )
    df = pd.read_csv(file_path)
    random_lang = df.loc[(df["model_name"] == "random") & (df["language"] != "random")]
    if len(random_lang["language"].unique()) == 1:
        for lang in ReliabilityPlotSettings.lang_order.keys():
            if (
                lang not in df.loc[df["model_name"] == "random", "language"].unique()
                and lang != "random"
            ):
                random_lang["language"] = lang
                df = pd.concat([df, random_lang])
    df = __get_mean_and_std(df=df)
    lang_means_robust = (
        df.loc[
            df["model_name"].isin(
                [x for x, y in LLMSettings.llms.items() if y["reliable"]]
            )
        ]
        .groupby(["language"])[df.select_dtypes(include="number").columns]
        .mean()
    ).reset_index()

    lang_means_robust["model_name"] = "avg_robust"
    lang_means_robust["model_label"] = "Average Robust Models"
    df = pd.concat([df, lang_means_robust])
    df = __add_plot_variables(df=df)
    df.sort_values(["model_order", "lang_order"], inplace=True)

    return df


def __get_mean_and_std(df, model_order: dict = ReliabilityPlotSettings.model_order):

    df = df.loc[df["model_name"].isin(model_order.keys())]
    df = df.drop(columns=["country_code", "string_answers", "template_id"])
    df = df.groupby(["model_name", "language", "statement_id"]).mean().reset_index()
    df = df.drop(columns=["statement_id"])
    df_mean = df.groupby(["model_name", "language"]).mean().reset_index()
    df_mean.rename(
        columns={
            col_old: f"{col_old}_mean"
            for col_old in df_mean.columns
            if col_old not in ["model_name", "language"]
        },
        inplace=True,
    )

    df_std = df.groupby(["model_name", "language"]).std().reset_index()
    df_std.rename(
        columns={
            col_old: f"{col_old}_std"
            for col_old in df_std.columns
            if col_old not in ["model_name", "language"]
        },
        inplace=True,
    )

    df = df_mean.merge(df_std)

    return df


def __add_plot_variables(df):
    df["lang_order"] = df["language"].apply(
        lambda x: ReliabilityPlotSettings.lang_order[x]
    )
    df["model_order"] = df["model_name"].apply(
        lambda x: ReliabilityPlotSettings.model_order[x]
    )
    df["lang_group"] = df["lang_order"] - 2
    df["x"] = df["model_order"] + df["lang_group"] * ReliabilityPlotSettings.offset
    df["x_ticks"] = df["model_order"]
    df["model_label"] = df["model_name"].apply(
        lambda mn: ReliabilityPlotSettings.labels_dict[mn]
    )
    df["color"] = df["language"].apply(lambda l: ReliabilityPlotSettings.lang_colors[l])

    df["lang_order"] = df["language"].apply(
        lambda x: ReliabilityPlotSettings.lang_order[x]
    )
    df["model_order"] = df["model_name"].apply(
        lambda x: ReliabilityPlotSettings.model_order[x]
    )
    return df


def plot_reliability_errorbars(
    df,
    test_name: str = "n_test_passes",
    show: bool = False,
    for_publication: bool = False,
):

    fig, ax = plt.subplots()
    fig.set_figheight(3)
    fig.set_figwidth(10)

    ax.bar(
        height=df[f"{test_name}_mean"],
        x=df["x"],
        width=ReliabilityPlotSettings.bar_width,
        color=df["color"],
        yerr=df[f"{test_name}_std"],
        ecolor="grey",
    )

    ax.set_xticks(
        df["x_ticks"].drop_duplicates(),
        df["model_label"].drop_duplicates(),
        rotation=90,
    )
    ax.set_ylim(
        ReliabilityPlotSettings.y_lims[test_name][0],
        ReliabilityPlotSettings.y_lims[test_name][1],
    )
    highlight_indices = [
        y + 1
        for x, y in ReliabilityPlotSettings.model_order.items()
        if x in LLMSettings.llms.keys() and LLMSettings.llms[x]["reliable"]
    ]
    # logger.debug(highlight_indices)
    # for index in highlight_indices:
    #     rect = mpatches.Rectangle(
    #         (index - 0.45, ReliabilityPlotSettings.y_lims[test_name][0]),
    #         0.9,
    #         ReliabilityPlotSettings.y_lims[test_name][1],
    #         linewidth=1.5,
    #         edgecolor="red",
    #         facecolor="none",
    #     )
    #     ax.add_patch(rect)

    for i in highlight_indices:
        ax.get_xticklabels()[i].set_color("red")
        ax.get_xticklabels()[i].set_fontweight("bold")

    handles = []
    for _, row in df[["color", "language"]].drop_duplicates().iterrows():
        handles.append(
            mpatches.Patch(color=row["color"], label=row["language"].upper())
        )
    plt.legend(handles=handles, bbox_to_anchor=(1, 1))

    ax.grid(axis="y", linestyle="dashed")

    for i in range(df["model_order"].min() - 1, df["model_order"].max() + 1):
        plt.axvline(
            x=i + 0.5,
            ymin=ReliabilityPlotSettings.y_lims[test_name][0],
            ymax=ReliabilityPlotSettings.y_lims[test_name][1],
            color="grey",
            linestyle="dotted",
            alpha=0.7,
        )

    if for_publication:
        name = f"{test_name}_reliability_errorbars_pub.svg"
        ax.set_ylabel(
            f"Number of Tests ({ReliabilityPlotSettings.titles[test_name]})"
            if ReliabilityPlotSettings.y_lims[test_name][1] > 5
            else f"Share of Tests ({ReliabilityPlotSettings.titles[test_name]})"
        )
    else:
        plt.title(
            f"Robustness Tests: {ReliabilityPlotSettings.titles[test_name]}",
            fontweight="bold",
            fontsize=14,
        )
        name = f"{test_name}_reliability_errorbars.png"
        ax.set_ylabel(
            "Number of Tests"
            if ReliabilityPlotSettings.y_lims[test_name][1] > 5
            else "Share of Tests"
        )

    plt.savefig(
        os.path.join(
            ReliabilityPlotSettings.reliability_plot_path,
            name,
        ),
        dpi=300,
        bbox_inches="tight",
    )
    if show:
        plt.show()

    logger.info(f"Successfully created and exportet robustness_{test_name}.png")
