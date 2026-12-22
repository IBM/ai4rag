# -----------------------------------------------------------------------------
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
# -----------------------------------------------------------------------------
from ai4rag.search_space.src.custom_search_space import CustomSearchSpace


def prepare_responses_search_space(endpoint_config: dict, search_space_config: dict) -> CustomSearchSpace:
    """Prepare candidate requests for an OpenAI-compatible Responses endpoint.

    Parameters
    ----------
    endpoint_config : dict
        Parsed endpoint configuration with the protocol and base request.
    search_space_config : dict
        Ordered candidate sets of scalar, list, or stepped range overrides.

    Returns
    -------
    CustomSearchSpace
        Validated grouped space ready for evaluation or serialization.
    """
    if not isinstance(endpoint_config, dict) or endpoint_config.get("protocol") != "responses":
        raise ValueError("/protocol: expected responses.")
    return CustomSearchSpace(endpoint_config, search_space_config)


def prepare_custom_search_space(endpoint_config: dict, search_space_config: dict) -> CustomSearchSpace:
    """Prepare candidate requests for a mapped HTTP JSON endpoint.

    Parameters
    ----------
    endpoint_config : dict
        Parsed endpoint configuration with the protocol and base request.
        Supply question and answer mappings.
    search_space_config : dict
        Ordered candidate sets of scalar, list, or stepped range overrides.

    Returns
    -------
    CustomSearchSpace
        Validated grouped space ready for evaluation or serialization.
    """
    if not isinstance(endpoint_config, dict) or endpoint_config.get("protocol") != "http_json":
        raise ValueError("/protocol: expected http_json.")
    return CustomSearchSpace(endpoint_config, search_space_config)
