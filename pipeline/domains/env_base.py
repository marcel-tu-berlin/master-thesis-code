# Minimum env reward that counts as a solved episode. MiniWoB pays 1 for a
# solved task and 0 otherwise.
CORRECT_REWARD_THRESHOLD = 0.5


class EnvDomain:
    """Base for OpenEnv-backed agentic domains.

    An env domain provides a TRL environment_factory (one fresh env per rollout
    slot), a seed-row train dataset, the eval-time prompt and tools, and the
    server module to launch. The model is driven through its native tool-calling
    chat template.
    """

    def make_env_factory(self, base_url, env_config=None, client_factory=None):
        """Return a zero-arg callable building one fresh env adapter per call."""
        raise NotImplementedError

    def build_seed_dataset(self, env_config=None, n=500, seed_base=0):
        """Return a HF Dataset of reset-kwarg rows (distinct seed per row)."""
        raise NotImplementedError

    def server_env(self, env_config=None) -> dict:
        """Extra process env vars for the env-server subprocess."""
        return {}

    def eval_tools(self, env):
        """The bound tool method(s) to expose to the model during eval.

        The eval loop passes these to apply_chat_template(tools=...).
        """
        raise NotImplementedError
