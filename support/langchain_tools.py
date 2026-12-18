import json
from langchain.tools import tool
from .tools import (
    get_order_details as _get_order_details,
    get_refund_history as _get_refund_history,
    check_delivery_status as _check_delivery_status,
    get_customer_risk_profile as _get_customer_risk_profile,
    search_knowledge_base as _search_knowledge_base,
)


def _to_tool_output(data) -> str:
    if isinstance(data, str):
        return data
    try:
        return json.dumps(data, ensure_ascii=False, default=str)
    except TypeError:
        return str(data)


@tool
def get_order_details(order_id: int) -> str:
    """Fetch complete order details including status, carrier, tracking number and days since order was placed. Use this when customer mentions their order or complains about delivery."""
    return _to_tool_output(_get_order_details(order_id))


@tool
def get_refund_history(user_id: int) -> str:
    """Get complete refund history for a user. Use this before making any refund related decisions."""
    return _to_tool_output(_get_refund_history(user_id))


@tool
def check_delivery_status(tracking_number: str, carrier: str) -> str:
    """Check current delivery status using tracking number and carrier. Use this when customer complains about delayed or missing delivery."""
    return _to_tool_output(_check_delivery_status(tracking_number, carrier))


@tool
def search_knowledge_base(query: str) -> str:
    """Search CoolBreeze AC company documents including refund policy, warranty policy, and product FAQs. Use this when customer asks about company policies, warranty coverage, warranty claims, refund eligibility, or any general product information that requires accurate company documentation."""
    return _to_tool_output(_search_knowledge_base(query))


@tool
def get_customer_risk_profile(user_id: int) -> str:
    """Get complete risk profile for a customer including order history, refund patterns and ratio. Use this to assess fraud risk."""
    return _to_tool_output(_get_customer_risk_profile(user_id))
