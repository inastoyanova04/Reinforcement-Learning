import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# to store all functions used for data analysis

def rmse_mc_pred(v_values, dp_value):
    """
    v_values: array of state-values, one for each episode
    dp_value: array of state-values (only one, as ground truth)
    """
    def helper(v_value, dp_value):
        rmse = np.sqrt(np.mean((np.subtract(v_value, dp_value))**2))
        return rmse

    rmse_array = np.array([helper(v_value, dp_value) for v_value in v_values])
    return rmse_array

def rmse_mc_control(q_value_dictionaries, dp_values):
    """
    q_value_dictionaries: a dictionaire key: state, value: list of q-action values
    dp_values: array of state-values (only one, as ground truth)
    """
    def helper(q_value_dict, dp_value):
        q_value_array = np.array([np.max(q_value_dict[state]) for state in sorted(q_value_dict.keys())])
        rmse = np.sqrt(np.mean((np.subtract(q_value_array, dp_value))**2))
        return rmse

    rmse_array = np.array([helper(q_dict, dp_values) for q_dict in q_value_dictionaries])
    return rmse_array

def rmse_pred(v_values, dp_value):
    """
    v_values: array of state-values, one for each episode
    dp_value: array of state-values (only one, as ground truth)
    """
    def helper(v_value, dp_value):
        rmse = np.sqrt(np.mean((np.subtract(v_value, dp_value))**2))
        return rmse

    rmse_array = np.array([helper(v_value, dp_value) for v_value in v_values])
    return rmse_array

def rmse_temporaldiff(q_values, dp_value):
    """
    q_values: (4, env.observation_space.n) dimensional array
    dp_values: array of state-values
    """
    def helper(q_value, dp_value):
        rmse = np.sqrt(np.mean((np.subtract(q_value, dp_value))**2))
        return rmse

    rmse_array = np.array([helper(q_value, dp_value) for q_value in q_values])
    return rmse_array

# visualization

def plot_policies(policies, n, shape, titles, filename="policy.png"):
    """
    Plots n different policies from n different algorithms in a row.

    policies: List of n policy arrays
    shape: Tuple indicating the shape of the grid (e.g., (4, 4))
    n: Int for number of policies
    titles: List of n strings for subplot titles
    """
    action_map = {0: '←', 1: '↓', 2: '→', 3: '↑'}
    policies = [np.array(policy) if isinstance(policy, list) else policy for policy in policies]

    fig, axes = plt.subplots(1, n, figsize=(8, 8))  # 1 row, 3 columns
    axes = np.atleast_1d(axes)  # Ensures `axes` is always iterable

    for ax, policy, title in zip(axes, policies, titles):
        policy_grid = np.array([action_map[a] for a in policy]).reshape(shape)

        ax.set_xticks(np.arange(shape[1] + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(shape[0] + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="black", linestyle='-', linewidth=2)
        ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)

        for i in range(shape[0]):
            for j in range(shape[1]):
                ax.text(j, i, policy_grid[i, j], ha='center', va='center', fontsize=16)

        ax.set_title(title)

    plt.tight_layout()
    plt.savefig('Data/' + filename, dpi=300)
    plt.show()

def heatmap_n(titles, filename="heatmap.png", *args):
    """
    Plots n different policies from n different algorithms in a row.

    titles: List of n strings for subplot titles
    filename: string for filename
    args: state value arrays (for each algorithm)
    """
    # Reshape them into 12x12 grid
    values = [values.reshape(12, 12) for values in args]

    # Create a figure with 3 subplots side by side
    fig, axes = plt.subplots(1, len(values), figsize=(18, 6))
    axes = np.atleast_1d(axes)  # Ensures `axes` is always iterable

    for i, ax in enumerate(axes):
        sns.heatmap(values[i], annot=True, square=True, cbar=False, cmap='Blues',
                    xticklabels=False, yticklabels=False, ax=ax)
        ax.set_title(titles[i])

    plt.tight_layout()  # Adjust layout to prevent overlap
    plt.savefig('Data/' + filename, dpi=300)

    plt.show()


