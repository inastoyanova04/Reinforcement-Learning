import numpy as np
import random
import copy


class RLAlgorithms:

    def __init__(self, env):
        self.env = env
        self.random_p = self.random_policy()

    def random_policy(self):
        """
        returns a random policy

        Returns:
            random_policy (list[int]): the random policy, which is a list of lenght env.observation_space.n and contains integers in the range of env.action_space.n
        """

        random_policy = []
        for state in range(self.env.observation_space.n):
            random_policy.append(self.env.action_space.sample())
        return random_policy

    # policy improvement based on random policy
    def policyEval(self, current_policy=None, gamma=0.9, theta=10 ** (-6)):
        """
        Implements policy evaluation.

        Args:
            current_policy (List[Int])
            gamma (Float)
            theta (Float)

        Returns:
            valuevector (np.array[float]): an array containing the value estimates for all the states
        """
        if current_policy == None:
            current_policy = self.random_p
        valueVector_old = np.zeros(self.env.observation_space.n)
        valueVector_new = valueVector_old.copy()  # updated for each iteration

        # the value of each state converges after a certain number of iterations

        def returnValue(self, valueVector, i, action):
            """
            Returns the expected reward for the given action in state i  based on the bellman equation as an iterative update rule

            Args:
                valueVector: List[Float]
                i: Int
                action: Int (from policy)
            Returns:
                the updated value for state i
            """
            expectation = 0
            for transitions in self.env.P[i][action]:
                trans_prob, next_state, reward, isTerminal = transitions
                expectation += trans_prob * (reward + gamma * valueVector[next_state])
            return expectation

        while True:
            for i in range(len(valueVector_old)):
                valueVector_new[i] = returnValue(self, valueVector_old, i, current_policy[i])

            if np.max(abs(valueVector_old - valueVector_new)) < theta:
                break
            else:
                valueVector_old = valueVector_new.copy()

        return valueVector_new


    def policy_iteration(self, gamma=0.9, progress_callback=None):
        """
        Implements policy iteration, i.e. iteratively evaluating a policy and updating it.

        Args:
            gamma: Float
            policy: List[Int]


        Returns:
            policy: List[Int]
            currentValueVector (np.array[float]): an array containing the value estimates for all the states
        """
        policy = self.random_p
        currentValueVector = self.policyEval()

        iteration = 0
        while True:
            iteration += 1
            if progress_callback:
                progress_callback("Policy Iteration", iteration, 0)

            policy_stable = True
            proposed_policy = policy.copy()

            for state in range(self.env.observation_space.n):
                old_action = policy[state]  #

                values_all_actions = []
                for action in self.env.P[state]:
                    expectation = 0
                    for p, next, reward, isTerminal in action:
                        expectation += p * (reward + gamma * currentValueVector[next])
                    values_all_actions.append(expectation)

                new_action = np.argmax(values_all_actions)
                proposed_policy[state] = new_action

                if old_action != new_action:
                    policy_stable = False

            if policy_stable:
                break

            policy = proposed_policy.copy()  # otherwise no change in next iteration
            currentValueVector = self.policyEval(policy)
        return policy, currentValueVector

    # Value Iteration
    def value_iteration(self, gamma=0.9, theta=10 ** (-6), progress_callback=None):
        """
        Implements value iteration, i.e. iteratively evaluating a policy and updating it.

        Args:
            gamma: Float
            theta: Float
            progress_callback: Bool

        Returns:
            policy_old List[Int]: the final policy
            valueVector_old np.array[Float]: the state values
        """
        policy_old = self.random_p
        valueVector_old = np.zeros(self.env.observation_space.n)

        def expect_action(valueVector_old, state, gamma):
            """
            function which implements the Bellman equation
            returns the updated value for state i and the best action
            """
            max_expectation = -0.5
            best_action = -1
            a = 0

            for action in self.env.P[
                state]:  # self.env.P[state] gives 4 lists: one for each action. One such a list contains 4 tuples.
                expectation = 0
                for p, next, reward, isTerminal in action:
                    # computes the expected reward given each action in the state
                    expectation += p * (reward + gamma * valueVector_old[next])
                if expectation > max_expectation:
                    # update the best action if the expectated reward icreases
                    max_expectation = expectation
                    best_action = a
                a += 1
            return max_expectation, best_action

        iteration = 0
        while True:
            iteration += 1
            if progress_callback:
                progress_callback("Value Iteration", iteration, 0)

            # one iteration of value and policy updating
            valueVector_new = valueVector_old.copy()
            policy_new = policy_old.copy()
            for i in range(len(valueVector_old)):
                # update the values and policy given the best action
                valueVector_new[i], policy_new[i] = expect_action(valueVector_old, i, gamma)
            # stop condition
            if np.max(abs(valueVector_old - valueVector_new)) < theta:
                break
            else:
                valueVector_old = valueVector_new.copy()
                policy_old = policy_new.copy()

        return policy_old, valueVector_old

    def first_visit_MC_prediction(self, policy, gamma=0.9, num_episodes=10000, progress_callback=None):
        """
        Implements the first visit MC-prediction algorithm.

        Args:
            policy: List[Int]
            gamma: Float
            num_episodes: Int
            progress_callback: Bool

        returns:
            V: List[Float]
            V_over_time: List[List[Float]]
            rewards_and_ep_over_time: List[List[int, int]]
        """
        # Initialize
        V = np.zeros(self.env.observation_space.n)  # List of
        returns = {s: [] for s in range(
            self.env.observation_space.n)}  # Dictionary {0: [], 1: [], 2: [], 3: [], 4: [], 5: [], 6: [], 7: [], 8: [], 9: [], 10: [], 11: [], 12: [], 13: [], 14: [], 15: []}
        v_over_time = []
        rewards_and_ep_over_time = []

        def generate_episode(policy):
            episode = []
            state, _ = self.env.reset()
            ep_length = 0
            while True:
                # if ep_length >= 200: # subject to change
                #     break
                action = policy[state]
                # state after taking action, reward of taking action, done: is next state terminal?
                next_state, reward, done, truncated, _ = self.env.step(action, render=False)
                episode.append((state, reward))
                state = next_state
                ep_length += 1
                if done or truncated:
                    break
            return episode


        for ep in range(num_episodes):

            if progress_callback:
                progress_callback("FV MC Prediction", ep, num_episodes)
            rewards = 0
            explored = set()
            episode = generate_episode(policy)
            G_val = 0
            for t in reversed(range(len(episode))):  # remember first-visit difference in pseudocode and formula
                state, reward = episode[t]
                G_val = reward + gamma * G_val
                rewards += reward
                if state not in explored:
                    explored.add(state)
                    returns[state].append(G_val)
                    V[state] = np.mean(returns[state])

            v_over_time.append(V.copy())
            rewards_and_ep_over_time.append([rewards, len(episode)])

        return V, v_over_time, rewards_and_ep_over_time



    def first_visit_MC_control(self, epsilon=0.1, gamma=0.9, decay_epsilon=False, num_episodes=10000, progress_callback=None):
        """
        First-Visit Monte Carlo Control with epsilon-soft policy.

        Args:
            epsilon: Float
            gamma: Float
            decay_epsilon: Bool
            num_episodes: Int
            progress_callback: Bool

        Returns:
            policy: dict[state] = action probabilities (np.array)
            Q: dict[state] = q-values for each action
            value_array: np.array of max Q-values per state
            q_value_over_time: list of Q-value snapshots over time
            rewards_and_ep: list of [total_reward, episode_length]
        """

        num_states = self.env.observation_space.n
        num_actions = self.env.action_space.n

        Q = {s: np.zeros(num_actions) for s in range(num_states)}
        returns = {(s, a): [] for s in range(num_states) for a in range(num_actions)}
        policy = {s: np.ones(num_actions) / num_actions for s in range(num_states)}

        q_value_over_time = []
        rewards_and_ep = []

        def choose_action(state):
            return np.random.choice(num_actions, p=policy[state])

        def generate_episode(max_steps=1250):
            episode = []
            state, _ = self.env.reset(render=False)

            steps = 0
            while steps < max_steps:
                if progress_callback and steps % 25 == 0:
                    progress_callback("First-Visit MC Control", i, num_episodes, steps)
                action = choose_action(state)
                next_state, reward, done, truncated, _ = self.env.step(action, render=False)
                episode.append((state, action, reward))
                state = next_state
                steps += 1

                if done or truncated:
                    break
            return episode

        initial_epsilon = epsilon
        final_epsilon = 0.05
        decay_rate = (final_epsilon / initial_epsilon) ** (1 / num_episodes)

        for i in range(num_episodes):
            if progress_callback:
                progress_callback("First-Visit MC Control", i, num_episodes)

            episode = generate_episode()
            G = 0
            visited = set()
            total_reward = 0

            for t in reversed(range(len(episode))):
                state, action, reward = episode[t]
                G = reward + gamma * G
                total_reward += reward

                if (state, action) not in visited:
                    visited.add((state, action))
                    returns[(state, action)].append(G)
                    Q[state][action] = np.mean(returns[(state, action)])

                    # Improve policy using ε-greedy
                    best_action = np.argmax(Q[state])
                    policy[state] = np.ones(num_actions) * (epsilon / num_actions)
                    policy[state][best_action] += 1.0 - epsilon

            q_value_over_time.append(copy.deepcopy(Q))
            rewards_and_ep.append([total_reward, len(episode)])

            if decay_epsilon:
                epsilon = max(final_epsilon, epsilon * decay_rate)

        value_array = np.array([np.max(Q[s]) for s in sorted(Q)])

        return policy, Q, value_array, q_value_over_time, rewards_and_ep

    def temporaldiff_pred(self, gamma=0.9, alpha=0.1, current_policy=None, episodes=10000, progress_callback=None):

        valueVector = np.zeros(self.env.observation_space.n)  # step-wise improvement
        value_over_time = []
        rewards_and_ep = []

        if current_policy == None:
            current_policy = self.random_p

        for episode in range(episodes):  # idk stopping condition, bc od step-wise improvement

            if progress_callback:
                progress_callback("Temporal Difference", episode, episodes)

            # one episode
            state, _ = self.env.reset()
            rewards = 0
            len_episode = 0
            while True:
                action = current_policy[state]
                nxt_state, reward, isTerminal, done, info = self.env.step(
                    action)  # gives for example {'agent': array([0, 1]), 'target': array([3, 3])} -0.1 False False {'distance': 5.0}
                rewards += reward
                len_episode += 1
                if done or isTerminal:
                    break
                else:
                    valueVector[state] += alpha * (reward + gamma * valueVector[nxt_state] - valueVector[state])
                    state = nxt_state

            rewards_and_ep.append([rewards, len_episode])
            value_over_time.append(valueVector.copy())

        return valueVector, value_over_time, rewards_and_ep


    def sarsa(self, gamma=0.9, alpha=0.1, epsilon=0.5, num_episodes=10000, decay_epsilon=False, progress_callback=None):
        """
        Implementation of SARSA algorithm.

        Args:
            gamma: Float, discount factor.
            alpha: Float, learning rate.
            epsilon: Float, exploration rate.
            num_episodes: int, number of episodes.
            decay_epsilon: bool, whether to decay epsilon.
            progress_callback: function used during data analysis

        Returns:
            policy:



        """
        num_actions = self.env.action_space.n
        num_states = self.env.observation_space.n
        qtable = np.zeros((num_actions, num_states))

        q_values_over_time = []
        rewards_and_ep = []

        epsilon_start = epsilon
        epsilon_end = 0.05
        decay_rate = 0.99

        def epsilon_greedy_action(state, epsilon):
            if np.random.rand() < epsilon:
                return np.random.choice(num_actions)
            else:
                return np.argmax(qtable[:, state])

        for episode in range(num_episodes):
            if decay_epsilon:
                epsilon = max(epsilon_end, epsilon * decay_rate)

            if progress_callback:
                progress_callback("SARSA", episode, num_episodes)

            total_reward = 0
            steps = 0
            state, _ = self.env.reset()
            action = epsilon_greedy_action(state, epsilon)

            max_steps = 1250
            done = False
            while not done and steps < max_steps:
                if progress_callback and steps % 25 == 0:
                    progress_callback("SARSA", episode, num_episodes, steps)

                next_state, reward, done_s, truncated, _ = self.env.step(action)
                done = done_s or truncated

                next_action = epsilon_greedy_action(next_state, epsilon)

                td_target = reward + gamma * qtable[next_action, next_state]
                td_error = td_target - qtable[action, state]
                qtable[action, state] += alpha * td_error

                state = next_state
                action = next_action
                total_reward += reward
                steps += 1

            q_values_over_time.append(qtable.copy())
            rewards_and_ep.append([total_reward, steps])

        policy = np.argmax(qtable, axis=0)
        value_array = np.max(qtable, axis=0)

        return policy, qtable, value_array, q_values_over_time, rewards_and_ep


    def q_learning(self, gamma=0.9, alpha=0.1, epsilon=0.5, num_episodes=10000, decay_epsilon=False,
                   progress_callback=None):
        num_actions = self.env.action_space.n
        num_states = self.env.observation_space.n
        qtable = np.zeros((num_actions, num_states))

        q_values_over_time = []
        rewards_and_ep = []

        epsilon_start = epsilon
        epsilon_end = 0.05
        decay_rate = 0.99

        def epsilon_greedy_action(state, epsilon):
            if np.random.rand() < epsilon:
                return np.random.choice(num_actions)
            else:
                return np.argmax(qtable[:, state])

        for episode in range(num_episodes):
            if decay_epsilon:
                epsilon = max(epsilon_end, epsilon * decay_rate)

            if progress_callback:
                progress_callback("Q-Learning", episode, num_episodes)

            state, _ = self.env.reset()
            done = False
            total_reward = 0
            steps = 0

            max_steps = 576
            while not done and steps < max_steps:
                if progress_callback and steps % 25 == 0:
                    progress_callback("Q-Learning", episode, num_episodes, steps)

                action = epsilon_greedy_action(state, epsilon)
                next_state, reward, done_s, truncated, _ = self.env.step(action)
                done = done_s or truncated

                # Q-learning update
                best_next_action_value = np.max(qtable[:, next_state])
                td_target = reward + gamma * best_next_action_value
                td_error = td_target - qtable[action, state]
                qtable[action, state] += alpha * td_error

                state = next_state
                total_reward += reward
                steps += 1

            q_values_over_time.append(qtable.copy())
            rewards_and_ep.append([total_reward, steps])

        policy = np.argmax(qtable, axis=0)
        value_array = np.max(qtable, axis=0)

        return policy, qtable, value_array, q_values_over_time, rewards_and_ep

