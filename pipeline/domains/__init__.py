"""Domain factory: `training.env` -> the EnvDomain instance.

Single source of truth for the dispatch, shared by training and evaluation. The
import is lazy so importing this package does not pull the environment's deps.
"""


def build_domain(config: dict):
    env = (config.get("training") or {}).get("env")
    if env == "browsergym":
        from domains.browsergym import BrowserGymDomain

        return BrowserGymDomain()
    raise NotImplementedError(f"Env: {env!r} (known: browsergym)")
