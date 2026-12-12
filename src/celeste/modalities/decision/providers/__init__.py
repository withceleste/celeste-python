"""Decision providers."""

from celeste.client import ClientSelector
from celeste.core import Provider

from ..client import DecisionClient
from .typesafe import TypeSafeDecisionClient

PROVIDERS: dict[Provider, ClientSelector[DecisionClient]] = {
    Provider.TYPESAFE: TypeSafeDecisionClient,
}
