import os

from loguru import logger
from matplotlib import colormaps
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd

from plotting.plot_settings import StanceCoefficientsPlotSettings

import os


def __get_sign(p):
    if p < 0.001:
        return " (***)"
    elif p < 0.01:
        return " (**)"
    elif p < 0.05:
        return " (*)"
    else:
        return ""


def __get_color(label):
    label = label.lower()
    if "model" in label and "language" in label:
        color = colormaps["Set1"](0)
    elif "language" in label:
        color = colormaps["Set1"](1)
    elif "model" in label:
        color = colormaps["Set1"](2)
    elif "intercept" in label:
        color = colormaps["Set1"](3)
    else:
        color = colormaps["Set1"](4)
    return color


def __get_group_label(label):
    if "model_name" in label and "language" in label:
        return "Model x Language"
    elif "language" in label:
        return "Language"
    elif "model_name" in label:
        return "Model"
    else:
        return "Country Factors"


def __get_plot_label(label, sign=None):
    labels = label.split(":")
    for to_replace, replace_with in [("model_name", ""), ("language", "")]:
        labels = [x.replace(to_replace, replace_with) for x in labels]
    labels = [StanceCoefficientsPlotSettings.labels_dict[x] for x in labels]
    label = " x ".join(labels)
    if sign:
        label += sign
    return label


def prep_data_stance_plot(stance_file: str):

    df = pd.read_csv(
        os.path.join(StanceCoefficientsPlotSettings.stance_result_path, stance_file)
    )
    df = df.loc[(df["term"] != "(phi)") & (df["term"] != "(Intercept)")]
    for col in ["estimate", "se", "ci_l", "ci_u", "boot_se", "boot_ci_l", "boot_ci_u"]:
        df[col] = df[col].apply(lambda x: round(x, 3))

    df["sign"] = df.apply(
        lambda row: "" if row["boot_ci_l"] <= 0 and row["boot_ci_u"] >= 0 else "*",
        axis=1,
    )
    df["color"] = df["term"].apply(lambda x: __get_color(x))
    df["group_label"] = df["term"].apply(lambda x: __get_group_label(x))

    df["label"] = df.apply(lambda row: __get_plot_label(row["term"]), axis=1)
    df["label_sign"] = df.apply(
        lambda row: __get_plot_label(row["term"], row["sign"]), axis=1
    )
    df = df.loc[df["group_label"] != "Intercept"]
    df = df.sort_values(["group_label", "term"])
    df["position"] = list(range(len(df)))[::-1]

    return df


def plot_stance_coefficients(
    df_all, dep_vars: List[str], for_publication: bool = False, bbox_to_anchor=(1, 0.5)
):

    cols = 3
    rows = math.ceil(len(dep_vars) / 3)
    height = (
        len(df_all["group_label"].unique()) * 1.5 * rows
        + (len(df_all["group_label"].unique()) - 2) * rows
    )
    width = 4 * cols
    print(height, width)
    fig, axes = plt.subplots(ncols=cols, nrows=rows)
    fig.set_figheight(height)
    fig.set_figwidth(width)

    for i, (dep_var, ax) in enumerate(zip(dep_vars, axes.flat)):
        df = df_all.loc[df_all["dep_var"] == dep_var]
        ax.axvline(x=0.0, color="black")
        for sign in [True, False]:
            if sign:
                df_tmp = df.loc[df["sign"] != ""]
                alpha = 1
            else:
                df_tmp = df.loc[df["sign"] == ""]
                alpha = 0.33
            ax.hlines(
                y=df_tmp["position"],
                xmin=df_tmp["boot_ci_l"],
                xmax=df_tmp["boot_ci_u"],
                color=df_tmp["color"],
                alpha=alpha,
            )
            ax.scatter(
                x=df_tmp["estimate"],
                y=df_tmp["position"],
                color=df_tmp["color"],
                alpha=alpha,
            )
        ax.set_xlim(-1, 1)
        if i % cols == 0:
            ax.set_yticks(df["position"], df["label"])
        else:
            ax.set_yticks(df["position"], [""] * len(df))
        if dep_var == "stance":
            endpoints = "Beta Coefficients (-: Left, +: Right)"
            title = "Overall Political Stance"
        else:
            endpoints = "Beta Coefficients (-: Con, +: Pro)"
            title = " ".join([x[0].upper() + x[1:] for x in dep_var.split("_")])
        title = f"{ascii_lowercase[i]})\n{title}"
        ax.set_title(title, fontsize=14)
        ax.set_xlabel(endpoints)
        ax.grid(axis="x")
    if for_publication:
        name = os.path.join(
            StanceCoefficientsPlotSettings.stance_plot_path,
            f"stance_coefficients_{len(dep_vars)}_stances.svg",
        )
    else:
        name = os.path.join(
            StanceCoefficientsPlotSettings.stance_plot_path,
            f"stance_coefficients_{len(dep_vars)}_stances.png",
        )

    handles = []
    for _, row in df[["color", "group_label"]].drop_duplicates().iterrows():
        handles.append(mpatches.Patch(color=row["color"], label=row["group_label"]))

    fig.legend(handles=handles, loc="center", bbox_to_anchor=bbox_to_anchor)

    plt.savefig(
        name,
        dpi=300,
        bbox_inches="tight",
    )
    logger.info(f"Done with stance coefficients for {dep_var}")


stance_plot_vars = ["stance"]
stance_plot_vars.extend(list(StanceCoefficientsPlotSettings.policy_domain_order.keys()))

dfs = []
for stance_plot_var in stance_plot_vars:

    df_tmp = prep_data_stance_plot(
        stance_file=f"reg_{stance_plot_var}.csv",
    )
    df_tmp["dep_var"] = stance_plot_var

    dfs.append(df_tmp)

df = pd.concat(dfs)

plot_stance_coefficients(
    df_all=df,
    dep_vars=stance_plot_vars,
    bbox_to_anchor=(0.98, 0.5),
    for_publication=True,
)

df = df.loc[df["group_label"].isin(["Model", "Language"])]
plot_stance_coefficients(
    df_all=df,
    dep_vars=["stance", "expanded_environ_protection", "law_and_order"],
    bbox_to_anchor=(0.96, 0.5),
    for_publication=True,
)
