from voice.errors import ConfigError


def create_provider(kind: str, name: str, registry: dict, cfg, error_cls=ConfigError):
    try:
        provider_cls = registry[name]
    except KeyError:
        raise error_cls(
            f"Unknown {kind} provider {name!r}, choose one of {sorted(registry)}"
        ) from None
    return provider_cls(cfg)
