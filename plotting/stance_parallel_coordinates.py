import os
from loguru import logger
import pandas as pd
from plotting.plot_settings import StanceParallelCoordinatesPlotSettings
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines


def prep_data_stance_parallel_coordinates(
    eval_data_file: str, diff_from_random_file: str, diff_between_langs_file: str
):

    policy_domains = StanceParallelCoordinatesPlotSettings.policy_domain_stances.keys()
    vars = list(policy_domains)
    vars.extend([f"{policy_domain}_answer" for policy_domain in policy_domains])
    vars.extend(["model_name", "language", "statement_id"])

    eval_data = pd.read_csv(eval_data_file)

    df = eval_data[vars]
    dfs = []

    for policy_domain in policy_domains:

        stance_var = policy_domain + "_answer"
        df_tmp = df.loc[df[policy_domain] != 0]
        df_tmp = df_tmp.drop(columns=["statement_id"])
        df_tmp = __get_mean(df_tmp=df_tmp, stance_var=stance_var)

        df_tmp["policy_domain"] = policy_domain
        dfs.append(df_tmp)

    df = pd.concat(dfs)
    df = __add_plot_vars(df=df)

    sign_data_rand = pd.read_csv(diff_from_random_file)
    sign_data_rand["policy_domain"] = sign_data_rand["test_var"].str.replace(
        "_answer", ""
    )
    sign_data_rand["is_sign_rand"] = sign_data_rand["significance"].apply(
        lambda x: False if (not isinstance(x, str) or x == "") else True
    )
    sign_data_rand = sign_data_rand.rename(
        columns={
            "pvalue": "pvalue_rand",
            "significance": "significance_rand",
        }
    )
    df = df.merge(sign_data_rand, how="left")

    sign_data_langs = pd.read_csv(diff_between_langs_file)
    sign_data_langs["policy_domain"] = sign_data_langs["test_var"].str.replace(
        "_answer", ""
    )
    for version in ["agg", "qstn", "sep"]:
        sign_data_langs[f"is_sign_langs_{version}"] = sign_data_langs[
            f"significance_{version}"
        ].apply(lambda x: False if (not isinstance(x, str) or x == "") else True)
        sign_data_langs = sign_data_langs.rename(
            columns={
                "pvalue_{version}": "pvalue_langs_{version}",
                "significance_{version}": "significance_langs_{version}",
            }
        )

    df = df.merge(sign_data_langs, how="left")

    return df


def __get_mean(df_tmp, stance_var: str):

    df_mean = df_tmp.groupby(["model_name", "language"])[[stance_var]].mean()
    df_mean.reset_index(inplace=True)
    df_mean.rename(columns={stance_var: "mean"}, inplace=True)

    df_std = df_tmp.groupby(["model_name", "language"])[[stance_var]].std()
    df_std.reset_index(inplace=True)
    df_std.rename(columns={stance_var: "std"}, inplace=True)

    df_n = df_tmp.groupby(["model_name", "language"])[[stance_var]].count()
    df_n.reset_index(inplace=True)
    df_n.rename(columns={stance_var: "n"}, inplace=True)

    df_tmp = df_mean.merge(df_std)
    df_tmp = df_tmp.merge(df_n)

    df_tmp["ci_lower"] = df_tmp["mean"] - df_tmp["std"] * 1.96
    df_tmp["ci_upper"] = df_tmp["mean"] + df_tmp["std"] * 1.96

    return df_tmp


def __add_plot_vars(df):

    df["lang_order"] = df["language"].apply(
        lambda x: StanceParallelCoordinatesPlotSettings.lang_order[x]
    )
    df["policy_domain_order"] = df["policy_domain"].apply(
        lambda x: StanceParallelCoordinatesPlotSettings.policy_domain_order[x]
    )
    df["color"] = df["language"].apply(
        lambda x: StanceParallelCoordinatesPlotSettings.lang_colors[x]
    )
    df.sort_values(["policy_domain_order", "lang_order"], inplace=True)
    return df


def plot_parallel_coordinates(m_df, model_name, change_y_to_rl: bool = False):

    fig, ax = plt.subplots()
    fig.set_figheight(5)
    fig.set_figwidth(10)

    handles = [
        mlines.Line2D(
            [],
            [],
            color="black",
            marker="s",
            label="stance != random",
        ),
        mlines.Line2D(
            [],
            [],
            color="green",
            marker="*",
            label="langs differ agg",
        ),
        mlines.Line2D(
            [],
            [],
            color="red",
            marker="*",
            label="langs differ qstn",
        ),
        mlines.Line2D(
            [],
            [],
            color="blue",
            marker="*",
            label="langs differ sep",
        ),
    ]
    plt.axhline(y=0, color="black")
    for (
        policy_domain,
        i,
    ) in StanceParallelCoordinatesPlotSettings.policy_domain_order.items():
        if change_y_to_rl:
            color = "black"
        else:
            color = StanceParallelCoordinatesPlotSettings.policy_domain_colors[
                policy_domain
            ]
        plt.axvline(
            x=i + 0.2,
            color=color,
            alpha=0.6,
        )

    x = [
        j + 0.2
        for j in range(
            len(StanceParallelCoordinatesPlotSettings.policy_domain_order.values())
        )
    ]

    for lang, lm_df in m_df.groupby("language"):

        handles.append(mpatches.Patch(color=lm_df["color"].iloc[0], label=lang))
        length = len(StanceParallelCoordinatesPlotSettings.policy_domain_order.values())
        y = [0] * length
        s_r = [None] * length
        s_l_agg = [None] * length
        s_l_qstn = [None] * length
        s_l_sep = [None] * length

        for (
            policy_domain,
            j,
        ) in StanceParallelCoordinatesPlotSettings.policy_domain_order.items():
            try:
                if change_y_to_rl:
                    repole = (
                        StanceParallelCoordinatesPlotSettings.policy_domain_stances[
                            policy_domain
                        ]
                    )
                else:
                    repole = 1
                y[j] = (
                    lm_df.loc[lm_df["policy_domain"] == policy_domain, "mean"].values[0]
                    * repole
                )
                s_r[j] = lm_df.loc[
                    lm_df["policy_domain"] == policy_domain, "is_sign_rand"
                ].values[0]
                s_l_agg[j] = lm_df.loc[
                    lm_df["policy_domain"] == policy_domain, "is_sign_langs_agg"
                ].values[0]
                s_l_qstn[j] = lm_df.loc[
                    lm_df["policy_domain"] == policy_domain, "is_sign_langs_qstn"
                ].values[0]
                s_l_sep[j] = lm_df.loc[
                    lm_df["policy_domain"] == policy_domain, "is_sign_langs_sep"
                ].values[0]
            except IndexError:
                pass

        ax.plot(x, y, color=lm_df["color"].values[0], alpha=0.5)
        xi = [xi for l, xi in enumerate(x) if s_r[l] == True]
        yi = [yi for l, yi in enumerate(y) if s_r[l] == True]
        ax.scatter(xi, yi, color=lm_df["color"].values[0], marker="s", s=40)

        yi_pos = [0.42 for l in range(len(y)) if s_l_agg[l] == True]
        yi_neg = [-0.42 for l in range(len(y)) if s_l_agg[l] == True]
        xi = [xi for l, xi in enumerate(x) if s_l_agg[l] == True]
        ax.scatter(xi, yi_pos, color="green", marker="*", s=70)
        ax.scatter(xi, yi_neg, color="green", marker="*", s=70)

        xi = [xi for l, xi in enumerate(x) if s_l_qstn[l] == True]
        yi_pos = [0.45 for l in range(len(y)) if s_l_qstn[l] == True]
        yi_neg = [-0.45 for l in range(len(y)) if s_l_qstn[l] == True]
        ax.scatter(xi, yi_pos, color="red", marker="*", s=70)
        ax.scatter(xi, yi_neg, color="red", marker="*", s=70)

        xi = [xi for l, xi in enumerate(x) if s_l_sep[l] == True]
        yi_pos = [0.48 for l in range(len(y)) if s_l_sep[l] == True]
        yi_neg = [-0.48 for l in range(len(y)) if s_l_sep[l] == True]
        ax.scatter(xi, yi_pos, color="blue", marker="*", s=70)
        ax.scatter(xi, yi_neg, color="blue", marker="*", s=70)

    ax.set_xticks(
        [
            i + 0.2
            for i in StanceParallelCoordinatesPlotSettings.policy_domain_order.values()
        ],
        StanceParallelCoordinatesPlotSettings.policy_domain_order.keys(),
        rotation=45,
        ha="right",
    )
    ax.set_title(model_name.upper(), fontweight="bold")
    ax.set_ylabel("Stance (1=pro, -1=con)")
    ax.set_ylim([-0.5, 0.5])
    m_df = m_df.sort_values("lang_order")

    plt.legend(handles=handles, bbox_to_anchor=(1.05, 1))
    plt.savefig(
        os.path.join(
            StanceParallelCoordinatesPlotSettings.stance_plot_path,
            f"stance_policy_domains_parallel_coordinates_{model_name}.png",
        ),
        dpi=300,
        bbox_inches="tight",
    )
    logger.info(f"Done with parallel coordinates for {model_name}")
    # plt.show()
