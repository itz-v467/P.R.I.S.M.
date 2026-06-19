from __future__ import annotations

import fnmatch
from pathlib import Path
from urllib.parse import urlparse

import yaml

from prism.core.config import get_settings


class DomainTrustResolver:
    """Resolve source trust from domain-specific URL pattern rules."""

    def __init__(self, domain: str | None = None, config_path: Path | None = None) -> None:
        settings = get_settings()
        self.domain = domain or settings.prism_domain
        path = config_path or Path(__file__).resolve().parent.parent / "config" / "domain_trust.yaml"
        with open(path, encoding="utf-8") as f:
            self._config = yaml.safe_load(f)

    def get_trust(self, source_url: str) -> float:
        domain_cfg = self._config.get("domains", {}).get(self.domain)
        if not domain_cfg:
            domain_cfg = self._config.get("domains", {}).get("general", {"rules": [{"pattern": "*", "trust": 0.70}]})

        url_lower = source_url.lower()
        hostname = urlparse(source_url).netloc.lower() or url_lower
        match_targets = {url_lower, hostname, f"*.{hostname}"}

        for rule in domain_cfg.get("rules", []):
            pattern = rule.get("pattern", "*").lower()
            for target in match_targets:
                if fnmatch.fnmatch(target, pattern) or fnmatch.fnmatch(hostname, pattern.lstrip("*.")):
                    return float(rule.get("trust", 0.70))
        return 0.70

    def list_rules(self, domain: str | None = None) -> list[dict]:
        d = domain or self.domain
        domain_cfg = self._config.get("domains", {}).get(d, {})
        return domain_cfg.get("rules", [])
