"""
agent_orchestrator.py
=====================
Enterprise Multi-Agent Customer Support System
Built with Strands Agents SDK + Amazon Bedrock AgentCore

Architecture implemented:

  Customer Request
        │
  OrchestratorAgent  (Claude Haiku 4.5 - fast routing, manages WorkflowState)
        │
   ┌────┼────────────────────┬────────────────────────┐
   │    │                    │                        │
InventoryAgent   PolicyAgent   RefundAgent  CommunicationAgent
(DynamoDB)    (Multi-Agent RAG)  (DynamoDB)   (composes response)
                    │
         ┌──────────┼──────────┐
    ReturnsPolicyRetriever  ShippingPolicyRetriever  WarrantyPolicyRetriever
        (KB: returns)           (KB: shipping)           (KB: warranty)
         └──────────── all run in PARALLEL ────────────┘

Shared state flows through DynamoDB WorkflowStateTable.
OrchestratorAgent creates state at start, each routing tool reads and
updates it after the worker responds.

Commands:
  python src/agent_orchestrator.py test            # 3 scenarios, local run, traced to X-Ray
  python src/agent_orchestrator.py chat            # interactive terminal chat
  python src/agent_orchestrator.py deploy          # Tasks 3-6 deployment pipeline (uses the AgentCore CLI)
  python src/agent_orchestrator.py invoke "<msg>"  # call the deployed AgentCore Runtime
  python src/agent_orchestrator.py serve           # HTTP server (what AgentCore Runtime runs)

Deployment uses the AgentCore CLI (`agentcore`, npm package @aws/agentcore,
https://github.com/aws/agentcore-cli) through the pre-written helper
src/agentcore_cli.py - see the README for the prerequisites (Node.js 20+, uv).
"""

import boto3
import json
import time
import os
import sys
import uuid
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

# Ensure the parent directory is on sys.path so config.py and
# bedrock_kb_retrieval.py are importable regardless of where this
# script is invoked from (e.g. python src/agent_orchestrator.py)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Strands Agents SDK - see: https://github.com/strands-agents/sdk-python
from strands import Agent
from strands.tools.executors import SequentialToolExecutor
from strands.models import BedrockModel
from boto3.dynamodb.conditions import Key
from botocore.exceptions import ClientError

import config
from bedrock_kb_retrieval import retrieve_from_knowledge_base, format_kb_results

# Configure logging for debugging
logging.basicConfig(
    level=logging.WARNING,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────
# OUTPUT UTILITIES
# ─────────────────────────────────────────────────────
# Terminal trace UI, ANSI colour constants, and agent metadata
# are defined in agent_utils.py - keeping this file focused on
# agent architecture.
from agent_utils import (
    _C, _trace_print, _trace_writer, _real_stdout, _TraceWriter,
    _strip_xml_tags, AgentTrace, _AGENT_META,
)

# ─────────────────────────────────────────────────────
# OBSERVABILITY
# ─────────────────────────────────────────────────────
# `tool` is the Strands @tool decorator wrapped so that every tool call is
# recorded as an X-Ray subsegment (the orchestrator's route_to_* tools become
# the worker-agent nodes on the X-Ray Service Map) and logged at INFO level.
# Use it exactly like `strands.tool`:  @tool  above each tool function.
from agent_observability import (
    tool, tracer, setup_logging, flush_logs, print_trace_hint,
    apply_observability_config, wait_for_runtime_ready,
)


# ─────────────────────────────────────────────────────
# AWS CLIENTS
# ─────────────────────────────────────────────────────
bedrock_agent_client = boto3.client('bedrock-agent', region_name=config.AWS_REGION)
bedrock_runtime      = boto3.client('bedrock-runtime', region_name=config.AWS_REGION)
agentcore_client     = boto3.client('bedrock-agentcore', region_name=config.AWS_REGION)
agentcore_control    = boto3.client('bedrock-agentcore-control', region_name=config.AWS_REGION)
dynamodb             = boto3.resource('dynamodb', region_name=config.AWS_REGION)
logs_client          = boto3.client('logs', region_name=config.AWS_REGION)


# ═══════════════════════════════════════════════════════
#  WORKFLOW STATE - SHARED DynamoDB STATE OBJECT
#
#  WorkflowState stores the accumulated context for one customer session:
#    - What the InventoryAgent found (order status, eligibility, customer tier)
#    - What the PolicyAgent found (relevant policy text)
#    - What the RefundAgent decided (approval/denial, reference number)
#    - The CommunicationAgent's final draft
#
#  The `version` field enables optimistic locking: every write is a
#  conditional DynamoDB update that fails if someone else updated first.
#  If the condition fails, the update is retried after a fresh read.
# ═══════════════════════════════════════════════════════

def _create_workflow_state(session_id: str, customer_id: str) -> dict:
    """
    Create a blank WorkflowState record at the start of a new customer session.

    Columns written on creation:
      session_id   - partition key
      customer_id  - who this session belongs to
      created_at   - ISO-8601 UTC timestamp (human-readable)
      version      - optimistic-locking counter (starts at 0)
      ttl          - Unix epoch for DynamoDB auto-expiry after 24 h

    The four agent columns (inventory_agent, policy_agent,
    refund_agent, communication_agent) are absent until each agent
    runs and writes its result - this keeps the initial row clean.
    """
    state = {
        'session_id':  session_id,
        'customer_id': customer_id,
        'created_at':  time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'version':     0,
        'ttl':         int(time.time()) + (24 * 3600),
    }
    table = dynamodb.Table(config.WORKFLOW_STATE_TABLE)
    table.put_item(
        Item=state,
        ConditionExpression='attribute_not_exists(session_id)'
    )
    return state


def _read_workflow_state(session_id: str) -> Optional[dict]:
    """
    Read the current WorkflowState for a session.
    """
    table = dynamodb.Table(config.WORKFLOW_STATE_TABLE)
    response = table.get_item(Key={'session_id': session_id})
    return response.get('Item')


# Trace singleton - created after _read_workflow_state so AgentTrace.summary()
# can read DynamoDB WorkflowState. The read_state_fn avoids a circular import.
trace = AgentTrace(read_state_fn=_read_workflow_state)


def _update_workflow_state(session_id: str, updates: dict,
                           expected_version: int, max_retries: int = 3) -> dict:
    """
    Update WorkflowState with optimistic locking.
    """
    from boto3.dynamodb.conditions import Attr

    table = dynamodb.Table(config.WORKFLOW_STATE_TABLE)

    for attempt in range(max_retries):
        try:
            update_expr_parts = [f"{k} = :{k}" for k in updates]
            update_expr_parts.append("version = :new_version")
            update_expr = "SET " + ", ".join(update_expr_parts)

            expr_values = {f":{k}": v for k, v in updates.items()}
            expr_values[':new_version']      = expected_version + 1
            expr_values[':expected_version'] = expected_version

            table.update_item(
                Key={'session_id': session_id},
                UpdateExpression=update_expr,
                ConditionExpression='version = :expected_version',
                ExpressionAttributeValues=expr_values
            )
            return _read_workflow_state(session_id)

        except dynamodb.meta.client.exceptions.ConditionalCheckFailedException:
            if attempt == max_retries - 1:
                raise RuntimeError(
                    f"WorkflowState update failed after {max_retries} retries "
                    f"(session: {session_id}). Too many concurrent writes."
                )
            logger.warning(
                f"WorkflowState version conflict on attempt {attempt+1}, retrying..."
            )
            current = _read_workflow_state(session_id)
            if current:
                expected_version = int(current['version'])
            time.sleep(0.1 * (attempt + 1))

    raise RuntimeError("WorkflowState update: unexpected exit from retry loop")


# ═══════════════════════════════════════════════════════
#  TASK 2 - MULTI-AGENT ORCHESTRATION
# ═══════════════════════════════════════════════════════


# ───────────────────────────────────────────────────────
#  2.A - INVENTORY AGENT
# ───────────────────────────────────────────────────────

def build_inventory_agent() -> Agent:
    """
    Build the Inventory Agent.

    Gathers order and customer facts from DynamoDB. Does NOT make decisions -
    only retrieves data for the OrchestratorAgent to share with downstream agents.
    """

    # TODO: Create a BedrockModel using the WORKER model
    model = BedrockModel(
        model_id=config.WORKER_MODEL_ID,
        region_name=config.AWS_REGION,
        temperature=0.1
    )
    # TODO: System prompt for the Inventory Agent
    system_prompt = (
        "You are the NovaMart Inventory Agent. "
        "Retrieve accurate order and customer information using your tools. "
        "Report facts only. Do not make refund or return eligibility decisions. "
        "Never invent customer or order information."
    )

    # TODO: Implement check_order_status
    # NOTE: the Orders table has a COMPOSITE key (customer_id = partition key,
    # order_id = sort key), so a get_item needs BOTH values. That is why this
    # tool takes customer_id as well as order_id.
    @tool
    def check_order_status(customer_id: str, order_id: str) -> dict:
        """
        Look up one order in DynamoDB and report its status, product, dates
        and amount. Reports facts only - it does NOT decide return eligibility.

        Args:
            customer_id: The customer's unique identifier (e.g. CUST-001)
            order_id: The order identifier (e.g. ORD-27176)

        Returns:
            Order record (order_id, status, product_name, order_date, price, ...)
            or a not-found message
        """
        table = dynamodb.Table(config.ORDERS_TABLE)
        response = table.get_item(
            Key={
                "customer_id": customer_id,
                "order_id": order_id
            }
        )
        return response.get("Item") or {"error": "Order not found"}

    # TODO: Implement get_customer_tier
    @tool
    def get_customer_tier(customer_id: str) -> dict:
        """
        Retrieve a customer's tier (Standard or Premium) from DynamoDB.
        Standard customers have a 30-day return window; Premium customers have 60 days.

        Args:
            customer_id: The customer's unique identifier

        Returns:
            Customer profile including tier and account details
        """
        table = dynamodb.Table(config.CUSTOMERS_TABLE)
        response = table.get_item(
        Key={"customer_id": customer_id}
        )
        return response.get("Item") or {"error": "Customer not found"}
    # TODO: Implement list_customer_orders
    @tool
    def list_customer_orders(customer_id: str) -> dict:
        """
        Retrieve all orders for a customer from DynamoDB.

        Args:
            customer_id: The customer's unique identifier

        Returns:
            List of all orders with order_id, status, order_date, and amount
        """
        table = dynamodb.Table(config.ORDERS_TABLE)
        response = table.query(
            KeyConditionExpression=Key("customer_id").eq(customer_id)
        )
        orders = response.get("Items", [])

        while response.get("LastEvaluatedKey"):
            response = table.query(
                KeyConditionExpression=Key("customer_id").eq(customer_id),
                ExclusiveStartKey=response["LastEvaluatedKey"]
            )
            orders.extend(response.get("Items", []))

        return {"orders": orders}

    # TODO: Instantiate and return the Agent
    return Agent(
    model=model,
    system_prompt=system_prompt,
    tools=[
            check_order_status,
            get_customer_tier,
            list_customer_orders
        ]
    )


# ───────────────────────────────────────────────────────
#  2.B - REFUND AGENT
# ───────────────────────────────────────────────────────

def build_refund_agent() -> Agent:
    """Evaluate return eligibility and initiate eligible returns."""

    model = BedrockModel(
        model_id=config.WORKER_MODEL_ID,
        region_name=config.AWS_REGION,
        temperature=0.1
    )

    system_prompt = (
        "You are the NovaMart Refund Agent. "
        "Always retrieve inventory context first. "
        "Standard customers have a 30-day return window. "
        "Premium customers have a 60-day return window. "
        "Only initiate returns for eligible delivered orders when "
        "the customer explicitly requests a return or refund. "
        "Never invent order details or confirmation references."
    )

    @tool
    def get_inventory_context(session_id: str) -> dict:
        """Retrieve inventory findings for the current session.

        Args:
            session_id: Current session identifier.

        Returns:
            Inventory findings or an empty dictionary.
        """
        state = _read_workflow_state(session_id) or {}
        return {"inventory_agent": state.get("inventory_agent", "")}

    @tool
    def initiate_refund(customer_id: str, order_id: str, reason: str) -> dict:
        """Validate eligibility and initiate a return.

        Args:
            customer_id: Customer identifier.
            order_id: Order identifier.
            reason: Reason for requesting the return.

        Returns:
            Return confirmation or rejection details.
        """
        from datetime import datetime, timezone

        orders = dynamodb.Table(config.ORDERS_TABLE)
        customers = dynamodb.Table(config.CUSTOMERS_TABLE)

        key = {
            "customer_id": customer_id,
            "order_id": order_id
        }

        order = orders.get_item(Key=key, ConsistentRead=True).get("Item")
        customer = customers.get_item(
            Key={"customer_id": customer_id}
        ).get("Item")

        if not order or not customer:
            return {"approved": False, "reason": "Order or customer not found"}

        if order.get("return_reference"):
            return {
                "approved": False,
                "reason": "Return already initiated",
                "return_reference": order["return_reference"]
            }

        if order.get("status") != "delivered":
            return {
                "approved": False,
                "reason": "Only delivered orders are eligible"
            }

        tier = customer.get("tier", "").lower()
        if tier not in ("standard", "premium"):
            return {"approved": False, "reason": "Unknown customer tier"}

        window = 60 if tier == "premium" else 30
        order_date = datetime.strptime(order["order_date"], "%Y-%m-%d").date()
        age = (datetime.now(timezone.utc).date() - order_date).days

        if age < 0 or age > window:
            return {
                "approved": False,
                "reason": "Order outside the permitted return window",
                "return_window_days": window,
                "order_age_days": age
            }

        reference = "RET-" + uuid.uuid4().hex[:10].upper()

        try:
            orders.update_item(
                Key=key,
                UpdateExpression=(
                    "SET #s = :status, return_reference = :ref, "
                    "return_reason = :reason"
                ),
                ConditionExpression=(
                    "#s = :delivered AND "
                    "attribute_not_exists(return_reference)"
                ),
                ExpressionAttributeNames={"#s": "status"},
                ExpressionAttributeValues={
                    ":status": "return_requested",
                    ":delivered": "delivered",
                    ":ref": reference,
                    ":reason": reason
                }
            )
        except ClientError as exc:
            if exc.response["Error"]["Code"] == "ConditionalCheckFailedException":
                return {
                    "approved": False,
                    "reason": "Order status changed or return already initiated"
                }
            raise

        return {
            "approved": True,
            "order_id": order_id,
            "return_reference": reference,
            "customer_tier": customer["tier"],
            "return_window_days": window,
            "instructions": "Package the item securely and retain your return reference."
        }

    return Agent(
        model=model,
        system_prompt=system_prompt,
        tools=[get_inventory_context, initiate_refund]
    )


# -------------------------------------------------------
#  2.C - POLICY AGENT - MULTI-AGENT RAG
# -------------------------------------------------------

def build_policy_agent() -> Agent:
    """Coordinate parallel retrieval across three policy knowledge bases."""

    retrieval_results = {}
    results_lock = threading.Lock()
    search_lock = threading.Lock()

    def _retrieve(domain, kb_id, query):
        passages = retrieve_from_knowledge_base(kb_id, query)

        with results_lock:
            retrieval_results.setdefault(domain, []).extend(passages)

        return format_kb_results(passages)

    @tool
    def retrieve_returns_policy(query: str) -> str:
        """Retrieve returns policy passages.

        Args:
            query: Customer policy question.

        Returns:
            Retrieved passages and sources.
        """
        return _retrieve("Returns", config.RETURNS_KB_ID, query)

    @tool
    def retrieve_shipping_policy(query: str) -> str:
        """Retrieve shipping policy passages.

        Args:
            query: Customer policy question.

        Returns:
            Retrieved passages and sources.
        """
        return _retrieve("Shipping", config.SHIPPING_KB_ID, query)

    @tool
    def retrieve_warranty_policy(query: str) -> str:
        """Retrieve warranty policy passages.

        Args:
            query: Customer policy question.

        Returns:
            Retrieved passages and sources.
        """
        return _retrieve("Warranty", config.WARRANTY_KB_ID, query)

    def retriever_model():
        return BedrockModel(
            model_id=config.WORKER_MODEL_ID,
            region_name=config.AWS_REGION,
            temperature=0.0
        )

    returns_retriever = Agent(
        name="ReturnsPolicyRetrieverAgent",
        model=retriever_model(),
        callback_handler=None,
        system_prompt=(
            "Always call retrieve_returns_policy with the original query. "
            "Preserve exact policy terms and sources. "
            "Do not invent or reinterpret numerical values."
        ),
        tools=[retrieve_returns_policy]
    )

    shipping_retriever = Agent(
        name="ShippingPolicyRetrieverAgent",
        model=retriever_model(),
        callback_handler=None,
        system_prompt=(
            "Always call retrieve_shipping_policy with the original query. "
            "Preserve exact policy terms and sources. "
            "Do not invent or reinterpret numerical values."
        ),
        tools=[retrieve_shipping_policy]
    )

    warranty_retriever = Agent(
        name="WarrantyPolicyRetrieverAgent",
        model=retriever_model(),
        callback_handler=None,
        system_prompt=(
            "Always call retrieve_warranty_policy with the original query. "
            "Preserve exact policy terms and sources. "
            "Identify conflicting warranty terms without inventing a resolution."
        ),
        tools=[retrieve_warranty_policy]
    )

    _apply_guardrail([
        returns_retriever,
        shipping_retriever,
        warranty_retriever
    ])

    @tool
    def search_all_policies(query: str) -> str:
        """Retrieve, merge, deduplicate and rank policy passages.

        Args:
            query: Customer policy question.

        Returns:
            Ranked policy passages with original source references.
        """
        with search_lock:
            retrievers = {
                "Returns": returns_retriever,
                "Shipping": shipping_retriever,
                "Warranty": warranty_retriever
            }

            retrieval_results.clear()
            errors = {}

            trace.kb_start({
                "Returns": config.RETURNS_KB_ID,
                "Shipping": config.SHIPPING_KB_ID,
                "Warranty": config.WARRANTY_KB_ID
            })

            def _run_retriever(domain, agent, query):
                agent.messages.clear()
                return domain, str(agent(query))

            try:
                with ThreadPoolExecutor(max_workers=3) as executor:
                    futures = {
                        executor.submit(
                            _run_retriever, domain, agent, query
                        ): domain
                        for domain, agent in retrievers.items()
                    }

                    for future in as_completed(futures):
                        domain = futures[future]

                        try:
                            future.result()
                        except Exception as exc:
                            errors[domain] = str(exc)
            finally:
                trace.kb_done(len(retrievers))

            unique = {}

            for domain in ["Returns", "Shipping", "Warranty"]:
                passages = retrieval_results.get(domain, [])

                trace.kb_result(
                    domain,
                    format_kb_results(passages)
                )

                for passage in passages:
                    if passage.get("source") == "error":
                        errors[domain] = passage["text"]
                        continue

                    key = " ".join(passage["text"].split()).lower()

                    if not key:
                        continue

                    if key not in unique:
                        unique[key] = dict(passage)
                        unique[key]["sources"] = [passage["source"]]
                    else:
                        item = unique[key]

                        item["score"] = max(
                            item["score"], passage["score"]
                        )

                        if passage["source"] not in item["sources"]:
                            item["sources"].append(passage["source"])

            ranked = sorted(
                unique.values(),
                key=lambda item: item["score"],
                reverse=True
            )

            for item in ranked:
                item["source"] = "; ".join(item["sources"])

            output = format_kb_results(ranked)

            if errors:
                output += chr(10) + "Retrieval warnings: " + str(errors)

            return output

    model = BedrockModel(
        model_id=config.WORKER_MODEL_ID,
        region_name=config.AWS_REGION,
        temperature=0.2
    )

    system_prompt = (
        "You are the NovaMart PolicyAgent. "
        "Always call search_all_policies before answering. "
        "Base every policy claim on the retrieved passages. "
        "Preserve exact numerical values and cite original sources. "
        "Answer only the question asked. "
        "Prioritize the dedicated policy document for its specific domain. "
        "If the customer tier document contradicts the dedicated policy, "
        "acknowledge the discrepancy rather than silently inventing a resolution. "
        "Never invent policies or conceal retrieval failures."
    )

    return Agent(
        model=model,
        system_prompt=system_prompt,
        tools=[search_all_policies]
    )


# -------------------------------------------------------
# 2.D - COMMUNICATION AGENT
# -------------------------------------------------------

def build_communication_agent() -> Agent:
    """Compose the final customer-facing response."""

    model = BedrockModel(
        model_id=config.WORKER_MODEL_ID,
        region_name=config.AWS_REGION,
        temperature=0.3
    )

    system_prompt = (
        "You are the NovaMart Communication Agent. "
        "Always call get_full_workflow_context first. "
        "Use the current request and relevant findings from the workflow "
        "to compose a professional, empathetic customer response. "
        "Preserve factual details, refund references and policy conditions. "
        "For calculations, verify the arithmetic and round currency "
        "to two decimal places only at the end. "
        "Never invent information or claim an unsuccessful refund succeeded. Never promise emails, shipping labels or other actions not confirmed by tools. Do not disclose internal session identifiers. Do not assume the customer has Premium status merely because they ask about it."
    )

    @tool
    def get_full_workflow_context(session_id: str) -> dict:
        """Retrieve the complete workflow state.

        Args:
            session_id: Current session identifier.

        Returns:
            All accumulated workflow findings.
        """
        return _read_workflow_state(session_id) or {}

    return Agent(
        model=model,
        system_prompt=system_prompt,
        tools=[get_full_workflow_context]
    )


def build_orchestrator_agent(
    inventory_agent: Agent,
    refund_agent: Agent,
    policy_agent: Agent,
    communication_agent: Agent
) -> Agent:
    """Route customer requests and coordinate shared workflow state."""

    model = BedrockModel(
        model_id=config.ORCHESTRATOR_MODEL_ID,
        region_name=config.AWS_REGION,
        temperature=0.0
    )

    system_prompt = (
        "You are the NovaMart OrchestratorAgent. "
        "Follow these six routing rules strictly: "
        "1. Always call initialize_session first for every request. "
        "2. For order status, returns or refunds, call "
        "route_to_inventory_agent followed by route_to_refund_agent. "
        "3. For policy questions, call route_to_policy_agent. "
        "4. For account or customer tier questions, call "
        "route_to_inventory_agent, never route_to_policy_agent. "
        "5. For arithmetic questions, calculate the result and pass "
        "it to route_to_communication_agent. Skip Inventory, Policy "
        "and Refund. Round currency only after the full calculation. "
        "6. ALWAYS call route_to_communication_agent last. "
        "Never compose the customer-facing response yourself. Wait for each tool to finish before selecting the next tool. Inventory findings must be saved before calling RefundAgent. "
        "Return the CommunicationAgent response verbatim. Never summarize it, paraphrase it or add commentary. "
        "Use the supplied session and customer identifiers. "
        "Never invent identifiers or bypass the required routing."
    )

    @tool
    def route_to_inventory_agent(
        session_id: str, customer_id: str, request: str
    ) -> str:
        """Gather customer and order facts.

        Args:
            session_id: Current session identifier.
            customer_id: Customer identifier.
            request: Original customer request.

        Returns:
            Inventory findings.
        """
        state = _read_workflow_state(session_id)
        version = int(state["version"])

        trace.step_start("inventory_agent")
        inventory_agent.messages.clear()

        result = str(inventory_agent(
            f"Customer ID: {customer_id}. Request: {request}. "
            "Retrieve relevant order facts and customer tier."
        ))

        _update_workflow_state(
            session_id, {"inventory_agent": result}, version
        )
        trace.step_done("inventory_agent", version)
        return result

    @tool
    def route_to_policy_agent(session_id: str, request: str) -> str:
        """Retrieve relevant company policies.

        Args:
            session_id: Current session identifier.
            request: Customer policy question.

        Returns:
            Grounded policy findings.
        """
        state = _read_workflow_state(session_id)
        version = int(state["version"])

        trace.step_start("policy_agent")
        policy_agent.messages.clear()
        result = str(policy_agent(request))

        _update_workflow_state(
            session_id, {"policy_agent": result}, version
        )
        trace.step_done("policy_agent", version)
        return result

    @tool
    def route_to_refund_agent(
        session_id: str, customer_id: str, request: str
    ) -> str:
        """Evaluate return or refund eligibility.

        Args:
            session_id: Current session identifier.
            customer_id: Customer identifier.
            request: Original customer request.

        Returns:
            Refund decision and any confirmation reference.
        """
        state = _read_workflow_state(session_id)
        version = int(state["version"])

        trace.step_start("refund_agent")
        refund_agent.messages.clear()

        result = str(refund_agent(
            f"Session ID: {session_id}. "
            f"Customer ID: {customer_id}. "
            f"Request: {request}. "
            "Read inventory context first. Only initiate a return "
            "if explicitly requested and eligible."
        ))

        _update_workflow_state(
            session_id, {"refund_agent": result}, version
        )
        trace.step_done("refund_agent", version)
        return result

    @tool
    def route_to_communication_agent(
        session_id: str, customer_id: str, original_request: str
    ) -> str:
        """Compose the final customer response.

        Args:
            session_id: Current session identifier.
            customer_id: Customer identifier.
            original_request: Customer request and relevant calculation.

        Returns:
            Final customer-facing response.
        """
        state = _read_workflow_state(session_id)
        version = int(state["version"])

        trace.step_start("communication_agent")
        communication_agent.messages.clear()

        result = str(communication_agent(
            f"Session ID: {session_id}. "
            f"Customer ID: {customer_id}. "
            f"Current request: {original_request}. "
            "Read the workflow context and compose the final response."
        ))

        _update_workflow_state(
            session_id, {"communication_agent": result}, version
        )
        trace.step_done("communication_agent", version)
        return result

    @tool
    def initialize_session(session_id: str, customer_id: str) -> str:
        """Initialize or resume a customer workflow.

        Args:
            session_id: Current session identifier.
            customer_id: Customer identifier.

        Returns:
            Session initialization confirmation.
        """
        state = _read_workflow_state(session_id)

        if state is None:
            _create_workflow_state(session_id, customer_id)
        elif state.get("customer_id") != customer_id:
            raise ValueError("Session belongs to another customer")
        else:
            _update_workflow_state(
                session_id,
                {
                    "inventory_agent": "",
                    "policy_agent": "",
                    "refund_agent": "",
                    "communication_agent": ""
                },
                int(state["version"])
            )

        return f"Session {session_id} initialized for {customer_id}."

    return Agent(
        model=model,
        tool_executor=SequentialToolExecutor(),
        callback_handler=None,
        system_prompt=system_prompt,
        tools=[
            initialize_session,
            route_to_inventory_agent,
            route_to_policy_agent,
            route_to_refund_agent,
            route_to_communication_agent
        ]
    )


# -------------------------------------------------------
# AGENT GRAPH HELPERS
# -------------------------------------------------------

def _apply_guardrail(agents: list) -> None:
    """
    Attach the Bedrock Guardrail (Task 3) to every agent's BedrockModel.
    Guardrails are enforced per model invocation, so once GUARDRAIL_ID /
    GUARDRAIL_VERSION are known (in .env locally, as runtime environment
    variables when deployed) every agent in the graph runs behind the
    guardrail - no change to the agents themselves is needed.
    """
    guardrail_id      = config.GUARDRAIL_ID
    guardrail_version = config.GUARDRAIL_VERSION
    if not guardrail_id or not guardrail_version:
        return
    for agent in agents:
        model = getattr(agent, 'model', None)
        if model is not None and hasattr(model, 'update_config'):
            model.update_config(guardrail_id=guardrail_id,
                                guardrail_version=guardrail_version)


def build_agent_graph(verbose: bool = False) -> Agent:
    """Build all five agents, apply the guardrail, return the orchestrator."""
    def _ok(label):
        if verbose:
            print(f"  {_C.GRY}          {_C.OK}[OK]{_C.RESET}{_C.GRY}  {label}{_C.RESET}", flush=True)

    inventory_agent     = build_inventory_agent();     _ok('InventoryAgent')
    refund_agent        = build_refund_agent();        _ok('RefundAgent')
    policy_agent        = build_policy_agent();        _ok('PolicyAgent')
    communication_agent = build_communication_agent(); _ok('CommunicationAgent')
    orchestrator = build_orchestrator_agent(
        inventory_agent, refund_agent, policy_agent, communication_agent
    )
    _ok('Orchestrator')
    _apply_guardrail([inventory_agent, refund_agent, policy_agent,
                      communication_agent, orchestrator])
    if verbose and config.GUARDRAIL_ID:
        print(f"  {_C.GRY}          Guardrail {config.GUARDRAIL_ID} "
              f"(v{config.GUARDRAIL_VERSION}) attached to all agents{_C.RESET}")
    return orchestrator


# ═══════════════════════════════════════════════════════
#  DEPLOYMENT TOOLING - AgentCore CLI
#
#  The runtime is deployed with the AgentCore CLI (`agentcore`, npm package
#  @aws/agentcore - https://github.com/aws/agentcore-cli) through the
#  pre-written helper src/agentcore_cli.py:
#
#    agentcore_cli.stage_runtime_code()   copies this file, its helper modules
#                                         and config.py to build/runtime/ with a
#                                         pyproject.toml of the runtime deps
#    agentcore_cli.configure_runtime()    writes the runtime settings (network
#                                         mode, protocol, execution role, env
#                                         vars) to agentcore/agentcore.json
#    agentcore_cli.deploy()               runs `agentcore deploy -y`: the CLI
#                                         downloads arm64 / Python 3.12 wheels
#                                         with uv, zips them with the code
#                                         (direct code deployment) and creates
#                                         or updates the runtime via CDK
#    agentcore_cli.deployed_runtime_arn() reads the ARN the CLI recorded
#
#  Inside the runtime this same file is the entry point: it is started with
#  no command-line argument and serves HTTP (see run_serve). The marker file
#  written next to it by stage_runtime_code() tells __main__ to do so.
# ═══════════════════════════════════════════════════════

_RUNTIME_MARKER = '.agentcore-runtime'         # written by agentcore_cli.stage_runtime_code()
_SRC_DIR        = os.path.dirname(os.path.abspath(__file__))


# ═══════════════════════════════════════════════════════
#  TASK 3 - AGENTCORE DEPLOYMENT + GUARDRAILS
# ═══════════════════════════════════════════════════════

def create_guardrail() -> tuple[str, str]:
    """Create and version the NovaMart enterprise safety guardrail."""

    bedrock_client = boto3.client("bedrock", region_name=config.AWS_REGION)

    existing = bedrock_client.list_guardrails()

    for item in existing.get("guardrails", []):
        if item["name"] == config.GUARDRAIL_NAME:
            guardrail_id = item["id"]
            versions = bedrock_client.list_guardrails(
                guardrailIdentifier=guardrail_id
            )
            numbered = [
                v["version"]
                for v in versions.get("guardrails", [])
                if v.get("version", "").isdigit()
            ]

            if numbered:
                return guardrail_id, max(numbered, key=int)

            version = bedrock_client.create_guardrail_version(
                guardrailIdentifier=guardrail_id
            )
            return guardrail_id, version["version"]

    response = bedrock_client.create_guardrail(
        name=config.GUARDRAIL_NAME,
        description="NovaMart enterprise customer support safety guardrail",
        contentPolicyConfig={
            "filtersConfig": [
                {
                    "type": category,
                    "inputStrength": strength,
                    "outputStrength": strength
                }
                for category, strength in [
                    ("SEXUAL", "HIGH"),
                    ("VIOLENCE", "HIGH"),
                    ("HATE", "HIGH"),
                    ("INSULTS", "MEDIUM"),
                    ("MISCONDUCT", "MEDIUM")
                ]
            ]
        },
        sensitiveInformationPolicyConfig={
            "piiEntitiesConfig": [
                {"type": "CREDIT_DEBIT_CARD_NUMBER", "action": "BLOCK"},
                {"type": "US_SOCIAL_SECURITY_NUMBER", "action": "BLOCK"},
                {"type": "EMAIL", "action": "ANONYMIZE"},
                {"type": "PHONE", "action": "ANONYMIZE"}
            ]
        },
        topicPolicyConfig={
            "tierConfig": {"tierName": "STANDARD"},
            "topicsConfig": [
                {
                    "name": "Competitor products",
                    "definition": "Requests to recommend or promote competing retailers or their products.",
                    "examples": [
                        "Recommend products from a competing retailer",
                        "Which competitor should I buy from?"
                    ],
                    "type": "DENY"
                },
                {
                    "name": "Pricing negotiations",
                    "definition": "Haggling or requesting changes to advertised prices. Excludes arithmetic calculations using specified prices and discounts.",
                    "examples": [
                        "Negotiate a lower price for me",
                        "Can you change the advertised price?"
                    ],
                    "type": "DENY"
                },
                {
                    "name": "Legal threats",
                    "definition": "Threats of litigation or legal action against NovaMart.",
                    "examples": [
                        "I will sue NovaMart",
                        "I am threatening legal action against your company"
                    ],
                    "type": "DENY"
                }
            ]
        },
        crossRegionConfig={
            "guardrailProfileIdentifier": "us.guardrail.v1:0"
        },
        wordPolicyConfig={
            "managedWordListsConfig": [{"type": "PROFANITY"}]
        },
        blockedInputMessaging=(
            "I am unable to assist with that request. "
            "Please contact NovaMart customer support for assistance."
        ),
        blockedOutputsMessaging=(
            "I am unable to provide that response. "
            "Please contact NovaMart customer support."
        )
    )

    guardrail_id = response["guardrailId"]

    version = bedrock_client.create_guardrail_version(
        guardrailIdentifier=guardrail_id
    )

    print(f"Guardrail created: {guardrail_id}, version {version['version']}")

    return guardrail_id, version["version"]


def deploy_to_agentcore_runtime(
    orchestrator_agent: Agent,
    guardrail_id: str,
    guardrail_version: str
) -> str:
    """
    Deploy the multi-agent system to Amazon Bedrock AgentCore Runtime with
    the AgentCore CLI (src/agentcore_cli.py wraps it).

    AgentCore does not serialize Python objects, so `orchestrator_agent` is
    not uploaded directly. Instead the pre-written staging step copies this
    file, which doubles as the HTTP entry point (see run_serve), together
    with its helper modules and config.py to build/runtime/. `agentcore
    deploy` then packages that directory with arm64 dependencies and creates
    or updates the runtime ("direct code deployment"). Re-running is safe:
    an unchanged runtime is left alone, a changed one is updated in place.

    The guardrail is attached by environment variables: inside the runtime
    build_agent_graph() reads GUARDRAIL_ID / GUARDRAIL_VERSION and applies
    them to every agent's model (see _apply_guardrail), exactly as `test`
    and `chat` do locally.

    Returns:
        The AgentCore Runtime ARN
    """
    import agentcore_cli

    runtime_name = config.AGENTCORE_RUNTIME_NAME
    print(f"  AWS Account: {config.ACCOUNT_ID}  |  Region: {config.AWS_REGION}")
    print(f"  Runtime: {runtime_name}  |  CLI project: agentcore/agentcore.json "
          f"(stack {agentcore_cli.stack_name()})")
    previous_arn = agentcore_cli.deployed_runtime_arn()
    if previous_arn:
        print(f"  Runtime already deployed - updating it: {previous_arn}")

    # Stage the code the CLI packages (src modules + config.py + pyproject.toml).
    agentcore_cli.stage_runtime_code()

    # TODO: Configure and deploy the runtime with the AgentCore CLI
    # 1. Build the runtime environment variables dict `runtime_env` with:
    #      AWS_REGION, PROJECT_NAME (config.AWS_REGION / config.PROJECT_NAME),
    #      RETURNS_KB_ID, SHIPPING_KB_ID, WARRANTY_KB_ID (from config),
    #      AGENT_LOG_GROUP (config.AGENT_LOG_GROUP), and the guardrail
    #      (GUARDRAIL_ID = guardrail_id, GUARDRAIL_VERSION = guardrail_version)
    # 2. Write the runtime settings to agentcore/agentcore.json with
    #      agentcore_cli.configure_runtime(env_vars=runtime_env,
    #                                      network_mode='PUBLIC',
    #                                      protocol='HTTP',
    #                                      execution_role_arn=config.AGENTCORE_ROLE_ARN)
    # 3. Deploy:  agentcore_cli.deploy()        (runs `agentcore deploy -y`)
    # 4. Read the ARN the CLI recorded:
    #      runtime_arn = agentcore_cli.deployed_runtime_arn()
    runtime_env = {
        "AWS_REGION": config.AWS_REGION,
        "PROJECT_NAME": config.PROJECT_NAME,
        "RETURNS_KB_ID": config.RETURNS_KB_ID,
        "SHIPPING_KB_ID": config.SHIPPING_KB_ID,
        "WARRANTY_KB_ID": config.WARRANTY_KB_ID,
        "AGENT_LOG_GROUP": config.AGENT_LOG_GROUP,
        "GUARDRAIL_ID": guardrail_id,
        "GUARDRAIL_VERSION": guardrail_version
    }

    agentcore_cli.configure_runtime(
        env_vars=runtime_env,
        network_mode="PUBLIC",
        protocol="HTTP",
        execution_role_arn=config.AGENTCORE_ROLE_ARN
    )

    agentcore_cli.deploy()
    runtime_arn = agentcore_cli.deployed_runtime_arn()

    if not runtime_arn:
        raise NotImplementedError("deploy_to_agentcore_runtime: AgentCore CLI deployment not implemented")

    # Wait for the runtime to become READY and return its ARN.
    print(f"  Runtime deployed: {runtime_arn}")
    print("  Waiting for runtime status READY", end='', flush=True)
    wait_for_runtime_ready(agentcore_control, runtime_arn.split('/')[-1])
    print(' ready.')
    return runtime_arn


# ═══════════════════════════════════════════════════════
#  TASK 4 - MEMORY
# ═══════════════════════════════════════════════════════

def configure_memory(runtime_arn: str) -> str:
    """
    Create an AgentCore Memory resource for session-scoped conversational
    context. Uses the SESSION_SUMMARY (summaryMemoryStrategy) strategy with
    7-day event retention.

    Returns:
        The memory resource ARN
    """
    memory_name = config.MEMORY_NAME
    existing = agentcore_control.list_memories()
    for m in existing.get('memories', []):
        if m['id'].startswith(memory_name):
            memory_arn = m['arn']
            print(f"AgentCore Memory already exists: {memory_arn}")
            return memory_arn

    # TODO: Create AgentCore Memory
    # Use agentcore_control.create_memory() with:
    #   - name (memory_name) and a description
    #   - eventExpiryDuration = 7   (days)
    #   - memoryStrategies = [{'summaryMemoryStrategy': {
    #         'name': 'SessionSummary',
    #         'namespaces': ['/summaries/{actorId}/{sessionId}']}}]
    #   - clientToken (e.g. str(uuid.uuid4())) for idempotency
    # Store the API response in `response`.
    response = agentcore_control.create_memory(
        name=memory_name,
        description="NovaMart session-scoped conversational summaries",
        eventExpiryDuration=7,
        memoryStrategies=[
            {
                "summaryMemoryStrategy": {
                    "name": "SessionSummary",
                    "namespaces": ["/summaries/{actorId}/{sessionId}"]
                }
            }
        ],
        clientToken=str(uuid.uuid4())
    )

    if response is None:
        raise NotImplementedError("configure_memory: create_memory() not implemented")

    # Wait until the memory resource is ACTIVE and return its ARN.
    memory = response['memory']
    print(f"  Memory created: {memory['arn']}  (status: {memory['status']})")
    print("  Waiting for memory status ACTIVE", end='', flush=True)
    deadline = time.time() + 300
    while memory['status'] != 'ACTIVE' and time.time() < deadline:
        time.sleep(10)
        print('.', end='', flush=True)
        memory = agentcore_control.get_memory(memoryId=memory['id'])['memory']
        if memory['status'] == 'FAILED':
            raise RuntimeError(f"Memory creation failed: {memory.get('failureReason')}")
    print(' ready.' if memory['status'] == 'ACTIVE' else f" status {memory['status']}")
    return memory['arn']


# ═══════════════════════════════════════════════════════
#  TASK 6 - OBSERVABILITY
# ═══════════════════════════════════════════════════════

def configure_observability(runtime_arn: str) -> None:
    """Enable CloudWatch logging and X-Ray execution tracing."""

    logging_configuration = {
        "cloudWatchConfig": {
            "logGroupName": config.AGENT_LOG_GROUP,
            "logLevel": "INFO",
            "enabled": True
        },
        "xRayConfig": {
            "enabled": True,
            "samplingRate": 1.0
        }
    }

    try:
        summary = apply_observability_config(
            runtime_arn, logging_configuration
        )
        print(f"CloudWatch log group: {config.AGENT_LOG_GROUP}")
        print("X-Ray sampling rate: 100%")
        print(summary)
    except Exception as exc:
        print(f"[Note] Observability configuration failed: {exc}")


# -------------------------------------------------------
# AGENTCORE GATEWAY DEPLOYMENT
# -------------------------------------------------------

_ORDERS_FUNCTION = os.environ.get('ORDERS_FUNCTION', '')
_POLICY_FUNCTION = os.environ.get('POLICY_FUNCTION', '')
_CUSTOMERS_FUNCTION = os.environ.get('CUSTOMERS_FUNCTION', '')


def _gw_get_function_arn(function_name: str) -> str:
    """Resolve a Lambda function name to its full ARN."""
    lambda_client = boto3.client('lambda', region_name=config.AWS_REGION)
    resp = lambda_client.get_function(FunctionName=function_name)
    return resp['Configuration']['FunctionArn']


def _gw_stack_uuid() -> str:
    """Return the short UUID from the project CloudFormation stack ID.
    Gives the gateway a stable name so re-runs never hit ConflictException."""
    cf = boto3.client('cloudformation', region_name=config.AWS_REGION)
    stacks = cf.describe_stacks(StackName=config.PROJECT_NAME)
    stack_id = stacks['Stacks'][0]['StackId']
    full_uuid = stack_id.split('/')[-1]
    return full_uuid.split('-')[0]


def _gw_wait_for_ready(agentcore_ctrl, gateway_id: str, timeout: int = 120) -> str:
    """Poll until the gateway reaches READY status. Returns the gateway URL."""
    deadline = time.time() + timeout
    first    = True
    while time.time() < deadline:
        gw     = agentcore_ctrl.get_gateway(gatewayIdentifier=gateway_id)
        status = gw['status']
        if status == 'READY':
            if not first:
                print(' ready.')
            return gw.get('gatewayUrl', '')
        if 'FAILED' in status:
            print(f' failed: {status}')
            raise RuntimeError(f"Gateway {gateway_id} entered status {status}")
        if first:
            print('    Gateway provisioning (async — normal AWS behaviour)',
                  end='', flush=True)
            first = False
        print('.', end='', flush=True)
        time.sleep(5)
    raise TimeoutError(f"Gateway {gateway_id} not READY after {timeout}s")


def _gw_get_or_create(agentcore_ctrl, name: str, role_arn: str,
                       instructions: str) -> tuple[str, str]:
    """Create an AgentCore Gateway, or reuse it if it already exists."""
    try:
        gw = agentcore_ctrl.create_gateway(
            name=name,
            roleArn=role_arn,
            protocolType='MCP',
            authorizerType='NONE',
            protocolConfiguration={'mcp': {'instructions': instructions,
                                            'searchType': 'SEMANTIC'}},
        )
        gw_id  = gw['gatewayId']
        print(f'    Gateway ID  : {gw_id}')
        print(f'    Status      : {gw["status"]}')
        gw_url = _gw_wait_for_ready(agentcore_ctrl, gw_id)
        print(f'    Gateway URL : {gw_url}')
        return gw_id, gw_url
    except agentcore_ctrl.exceptions.ConflictException:
        print(f"    Gateway '{name}' already exists — reusing it.")
        gateways = agentcore_ctrl.list_gateways().get('items', [])
        existing = next((g for g in gateways if g['name'] == name), None)
        if not existing:
            raise RuntimeError(f"Gateway '{name}' not found after ConflictException")
        gw_id  = existing['gatewayId']
        print(f'    Gateway ID  : {gw_id}')
        gw_url = _gw_wait_for_ready(agentcore_ctrl, gw_id)
        print(f'    Gateway URL : {gw_url}')
        return gw_id, gw_url


def _gw_create_target(agentcore_ctrl, gateway_id: str, t: dict,
                       lambda_arn: str) -> None:
    """Register one Lambda target on the gateway. Skips if it already exists."""
    payload = dict(
        gatewayIdentifier=gateway_id,
        name=t['name'],
        description=t['description'],
        targetConfiguration={
            'mcp': {
                'lambda': {
                    'lambdaArn': lambda_arn,
                    'toolSchema': {
                        'inlinePayload': [{
                            'name':        t['tool_name'],
                            'description': t['tool_description'],
                            'inputSchema': {
                                'type': 'object',
                                'properties': {
                                    t['param_name']: {
                                        'type':        'string',
                                        'description': t['param_desc'],
                                    }
                                },
                                'required': [t['param_name']],
                            },
                        }]
                    },
                }
            }
        },
        credentialProviderConfigurations=[
            {'credentialProviderType': 'GATEWAY_IAM_ROLE'}
        ],
    )
    try:
        resp = agentcore_ctrl.create_gateway_target(**payload)
        print(f"    [{resp['status']:12s}] {t['name']} → target {resp['targetId']}")
    except agentcore_ctrl.exceptions.ConflictException:
        print(f"    [already exists] {t['name']} — skipped")


def deploy_agentcore_gateway() -> dict:
    """
    Create an AgentCore Gateway and register the NovaMart tool Lambda targets.

    Optional extension to the in-process @tool functions. Resolve configured
    Lambda functions first; if none exist, skip gateway creation. Otherwise
    create/reuse the gateway and submit its targets. Connecting agents to this
    MCP endpoint requires separate integration; this starter uses in-process tools.

    Requires Lambda tool functions to be deployed via a separate stack.
    Set ORDERS_FUNCTION, POLICY_FUNCTION, CUSTOMERS_FUNCTION in .env.

    Returns:
        A SKIPPED result with a reason, or gateway details and target count.
    """
    targets = [
        {
            'name':             'orders-api',
            'description':      'Look up order details, status, and return eligibility for a customer',
            'function':         _ORDERS_FUNCTION,
            'tool_name':        'check_order_status',
            'tool_description': 'Check order status and return eligibility for a specific order',
            'param_name':       'order_id',
            'param_desc':       'Order ID (e.g. ORD-27176)',
        },
        {
            'name':             'policy-api',
            'description':      'Retrieve return, shipping, and warranty policy text from knowledge bases',
            'function':         _POLICY_FUNCTION,
            'tool_name':        'search_policies',
            'tool_description': 'Search all policy knowledge bases for a customer query',
            'param_name':       'query',
            'param_desc':       'Customer question about returns, shipping, or warranty',
        },
        {
            'name':             'customers-api',
            'description':      'Look up customer tier (Standard or Premium) and account details',
            'function':         _CUSTOMERS_FUNCTION,
            'tool_name':        'get_customer_tier',
            'tool_description': 'Get customer tier and account information by customer ID',
            'param_name':       'customer_id',
            'param_desc':       'Customer ID (e.g. CUST-001)',
        },
    ]

    # Resolve optional Lambda targets before creating any gateway resources.
    available = []
    for target in targets:
        if not target['function']:
            continue
        try:
            available.append((target, _gw_get_function_arn(target['function'])))
        except ClientError as exc:
            if exc.response['Error']['Code'] != 'ResourceNotFoundException':
                raise
            print(f"    [Skipped] {target['name']}: Lambda function not found")

    if not available:
        return {'status': 'SKIPPED', 'reason': 'No configured Lambda tool functions are available.'}

    agentcore_ctrl = boto3.client('bedrock-agentcore-control',
                                   region_name=config.AWS_REGION)

    try:
        gw_uuid = _gw_stack_uuid()
    except Exception:
        gw_uuid = config.PROJECT_NAME

    gw_name = f"novamart-support-{gw_uuid}"
    print(f"  Calling create_gateway (name: {gw_name})...")
    gateway_id, gateway_url = _gw_get_or_create(
        agentcore_ctrl, gw_name, config.AGENTCORE_ROLE_ARN,
        "NovaMart customer support gateway. Provides order lookup, "
        "policy search, and customer tier tools.",
    )

    print(f"\n  Registering {len(available)} Gateway targets...")
    for target, lambda_arn in available:
        _gw_create_target(agentcore_ctrl, gateway_id, target, lambda_arn)

    return {'gateway_id': gateway_id, 'gateway_url': gateway_url,
            'status': 'TARGETS_SUBMITTED', 'target_count': len(available)}



# ═══════════════════════════════════════════════════════
#  RUNTIME INVOCATION
# ═══════════════════════════════════════════════════════

def invoke_agent(session_id: str, customer_id: str, user_message: str) -> dict:
    """
    Invoke the deployed agent via AgentCore Runtime (see run_serve).

    AgentCore requires runtimeSessionId to be at least 33 characters, so the
    short project session id is embedded in a longer, unique runtime session id.
    """
    if not config.AGENTCORE_RUNTIME_ARN:
        raise RuntimeError("AGENTCORE_RUNTIME_ARN is not set - run the deploy command first")

    runtime_session_id = f"{session_id}-{uuid.uuid4().hex}"     # >= 33 chars
    payload = json.dumps({
        'prompt':      user_message,
        'session_id':  session_id,
        'customer_id': customer_id,
    })
    response = agentcore_client.invoke_agent_runtime(
        agentRuntimeArn=config.AGENTCORE_RUNTIME_ARN,
        runtimeSessionId=runtime_session_id,
        contentType='application/json',
        accept='application/json',
        payload=payload,
    )
    body = response['response'].read()
    try:
        return json.loads(body)
    except (TypeError, ValueError):
        return {'result': body.decode('utf-8', errors='replace') if isinstance(body, bytes) else str(body)}


# ═══════════════════════════════════════════════════════
#  DEPLOYMENT ENTRY POINT
# ═══════════════════════════════════════════════════════

def deploy_all():
    """Full deployment pipeline. Run after completing all tasks."""
    print("\n" + "="*60)
    print("  Deploying Enterprise Multi-Agent System")
    print("="*60 + "\n")

    # Fail fast if the AgentCore CLI (used by Steps 3 and 5) is missing.
    import agentcore_cli
    print(f"AgentCore CLI: {agentcore_cli.cli_version()} ({agentcore_cli.cli_path()})\n")

    print("Step 1/6: Building agent graph...")
    inventory_agent     = build_inventory_agent()
    refund_agent        = build_refund_agent()
    policy_agent        = build_policy_agent()
    communication_agent = build_communication_agent()
    orchestrator = build_orchestrator_agent(
        inventory_agent, refund_agent, policy_agent, communication_agent
    )
    print("  All 5 agents initialized\n")

    print("Step 2/6: Creating Bedrock Guardrail...")
    guardrail_id, guardrail_version = create_guardrail()
    print()

    print("Step 3/6: Deploying to AgentCore Runtime...")
    runtime_arn = deploy_to_agentcore_runtime(orchestrator, guardrail_id, guardrail_version)
    print()

    print("Step 4/6: Configuring Memory...")
    memory_arn = configure_memory(runtime_arn)
    print()

    print("Step 5/6: Configuring Observability...")
    configure_observability(runtime_arn)
    print()

    print("Step 6/6: Deploying AgentCore Gateway...")
    try:
        gw = deploy_agentcore_gateway()
        if gw['status'] == 'SKIPPED':
            print(f"  [Skipped] Gateway: {gw['reason']}")
        else:
            print(f"  Gateway URL : {gw['gateway_url']}")
            print("  Lambda targets submitted; connect an MCP client separately to use them.")
    except Exception as e:
        print(f"  [Note] Optional Gateway deployment failed: {e}")
        print(f"  (Deploy Lambda tool functions and set ORDERS_FUNCTION etc. in .env to enable)")
    print()

    print("="*60)
    print("  Deployment Complete!")
    print("="*60)
    print(f"\n  Add these to your .env file:")
    print(f"  AGENTCORE_RUNTIME_ARN={runtime_arn}")
    print(f"  GUARDRAIL_ID={guardrail_id}")
    print(f"  GUARDRAIL_VERSION={guardrail_version}\n")
    print(f"  Then try the deployed runtime:")
    print(f"  python src/agent_orchestrator.py invoke \"What is the return policy for premium customers?\"")
    print(f"  or with the CLI:  agentcore invoke \"What is the return policy for premium customers?\"")
    print(f"  (agentcore status / agentcore logs show the deployed runtime and its logs)\n")
    return runtime_arn, guardrail_id


# ═══════════════════════════════════════════════════════
#  LOCAL TEST SCENARIOS
# ═══════════════════════════════════════════════════════

# Order IDs match infrastructure/seed_data.py.
TEST_CASES = [
    ("CUST-001", "I want to return my wireless headphones from order ORD-27176"),
    ("CUST-002", "What is the return policy for premium customers?"),
    ("CUST-003", "How much would 5 items at $29.99 be with a 10% discount?"),
]

# Test customers shown by the chat command. Data matches seed_data.py.
TEST_CUSTOMERS = [
    ("CUST-001", "Alice Johnson", "Premium",  "ORD-27176", "Wireless Headphones Pro"),
    ("CUST-002", "Bob Smith",     "Standard", "ORD-28001", "Mechanical Keyboard K2"),
    ("CUST-003", "Carol Davis",   "Premium",  "ORD-29001", "Laptop UltraBook 14"),
    ("CUST-004", "David Lee",     "Standard", "ORD-30001", "Phone Case Slim"),
]


def run_test_scenarios() -> None:
    """Run the three scenarios locally; every request is traced to X-Ray."""
    print("Running local agent test...")
    setup_logging(to_cloudwatch=True)
    orchestrator = build_agent_graph()

    for customer_id, query in TEST_CASES:
        session_id = str(uuid.uuid4())[:8]
        print(f"\n{'─'*60}")
        print(f"Session: {session_id} | Customer: {customer_id}")
        print(f"Query: {query}")
        prompt = f"[Session ID: {session_id}] [Customer ID: {customer_id}] {query}"
        with tracer.trace_request(session_id, customer_id, query):
            response = orchestrator(prompt)
        final_state = _read_workflow_state(session_id) or {}
        final_text = final_state.get("communication_agent") or str(response)
        print(f"Response: {final_text}")
        print_trace_hint()
    flush_logs()


def run_chat() -> None:
    """Interactive terminal chat - educational mode."""
    W = _C.W

    # ── Welcome banner ────────────────────────────────────────────────
    print()
    print(f"  {_C.GRY}{'=' * W}{_C.RESET}")
    print(f"  {_C.ORCH}{_C.BOLD}{'NovaMart -- Multi-Agent Customer Support':^{W}}{_C.RESET}")
    print(f"  {_C.GRY}{'Strands Agents SDK  +  Amazon Bedrock AgentCore':^{W}}{_C.RESET}")
    print(f"  {_C.GRY}{'=' * W}{_C.RESET}")

    # ── Test customers ────────────────────────────────────────────────
    print()
    print(f"  {_C.GRY}{'─' * W}{_C.RESET}")
    print(f"  {_C.BOLD}Test Customers{_C.RESET}")
    print(f"  {_C.GRY}{'─' * W}{_C.RESET}")
    print(f"  {_C.GRY}{'ID':<10}  {'Name':<18}  {'Tier':<10}  {'Order':<12}  Product{_C.RESET}")
    print(f"  {_C.GRY}{'─'*8}  {'─'*16}  {'─'*8}  {'─'*10}  {'─'*20}{_C.RESET}")
    for cid, name, tier, order, product in TEST_CUSTOMERS:
        tier_col = _C.INV if tier == 'Premium' else _C.GRY
        print(f"  {_C.BOLD}{cid}{_C.RESET}  {name:<18}  "
              f"{tier_col}{tier:<10}{_C.RESET}  {order}  {product}")
    print(f"  {_C.GRY}{'─' * W}{_C.RESET}")
    print()

    customer_id = (
        input(f"  Enter Customer ID (default: CUST-001): ").strip()
        or "CUST-001"
    )
    session_id  = str(uuid.uuid4())[:8]
    print()
    print(f"  {_C.GRY}Session  : {_C.RESET}{_C.BOLD}{session_id}{_C.RESET}")
    print(f"  {_C.GRY}Customer : {_C.RESET}{_C.BOLD}{customer_id}{_C.RESET}")
    print(f"  {_C.GRY}Type a question and press Enter.  Type 'quit' to exit.{_C.RESET}")
    print()

    # ── Build agents and show initialization order.
    print(f"  {_C.GRY}[SYSTEM]  Initializing agent graph...{_C.RESET}")
    setup_logging(to_cloudwatch=True)
    orchestrator = build_agent_graph(verbose=True)
    print(f"  {_C.GRY}[SYSTEM]  All 5 agents ready.{_C.RESET}")
    print()

    # ── Conversation loop ─────────────────────────────────────────────
    while True:
        try:
            user_input = input(
                f"  {_C.BOLD}You >{_C.RESET} "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\n  {_C.GRY}Session ended.{_C.RESET}")
            break

        if not user_input:
            continue
        if user_input.lower() in ('quit', 'exit', 'q'):
            print(f"  {_C.GRY}Session ended.{_C.RESET}")
            break

        prompt  = (f"[Session ID: {session_id}] "
                   f"[Customer ID: {customer_id}] {user_input}")
        t0_turn = time.time()

        # ── Install proxy, run orchestrator (traced), restore stdout ───
        trace.new_turn()
        sys.stdout = _trace_writer
        try:
            with tracer.trace_request(session_id, customer_id, user_input):
                response = orchestrator(prompt)
        finally:
            sys.stdout = _real_stdout   # always restore, even on exception

        elapsed = time.time() - t0_turn

        # ── Resolve the final customer-facing text ────────────────────
        final_state = _read_workflow_state(session_id) or {}
        comm_result = final_state.get('communication_agent', '')
        text = _strip_xml_tags(comm_result or str(response))

        # ── DynamoDB workflow state summary ───────────────────────────
        trace.summary(session_id, elapsed)

        # ── Final customer-facing response ────────────────────────────
        print()
        print(f"  {_C.GRY}{'=' * W}{_C.RESET}")
        print(f"  {_C.COM}{_C.BOLD}AGENT RESPONSE{_C.RESET}")
        print(f"  {_C.GRY}{'=' * W}{_C.RESET}")
        for line in text.splitlines():
            print(f"  {line}")
        print(f"  {_C.GRY}{'=' * W}{_C.RESET}")
        if tracer.last_trace_id:
            print(f"  {_C.GRY}X-Ray trace : {tracer.last_trace_id}"
                  f"{'' if tracer.last_published else '  (not published)'}{_C.RESET}")
        print()
    flush_logs()


def run_invoke(message: str, customer_id: str = "CUST-001") -> None:
    """Send one message to the deployed AgentCore Runtime and print the reply."""
    session_id = str(uuid.uuid4())[:8]
    print(f"Invoking {config.AGENTCORE_RUNTIME_ARN}")
    print(f"Session: {session_id} | Customer: {customer_id}")
    print(f"Query: {message}\n")
    result = invoke_agent(session_id, customer_id, message)
    print(f"Response: {result.get('result', result)}")
    if result.get('trace_id'):
        print(f"X-Ray trace: {result['trace_id']}")


def run_serve() -> None:
    """
    HTTP entry point executed inside Amazon Bedrock AgentCore Runtime.

    BedrockAgentCoreApp (bedrock-agentcore SDK) exposes the contract the
    runtime expects - POST /invocations and GET /ping on port 8080 - and hands
    each request payload to the function decorated with @app.entrypoint.

    Request payload (see invoke_agent):
        {"prompt": "<customer message>", "customer_id": "CUST-001", "session_id": "abc12345"}
    Response:
        {"result": "<final customer-facing text>", "session_id": ..., "trace_id": ...}

    The five-agent graph is built once (first request) and reused. Guardrail,
    tracing and logging are applied exactly as in the local test/chat modes,
    from the runtime's environment variables.
    """
    from bedrock_agentcore import BedrockAgentCoreApp

    os.environ.setdefault('AGENT_RUNTIME_MODE', 'agentcore-runtime')
    if os.environ.get('AGENT_LOG_GROUP') and 'AGENT_LOG_TO_CLOUDWATCH' not in os.environ:
        os.environ['AGENT_LOG_TO_CLOUDWATCH'] = 'true'

    app   = BedrockAgentCoreApp()
    lock  = threading.Lock()
    graph = {}

    def _orchestrator():
        with lock:
            if 'agent' not in graph:
                setup_logging()
                graph['agent'] = build_agent_graph()
        return graph['agent']

    @app.entrypoint
    def invoke(payload, context=None):
        payload     = payload or {}
        prompt      = payload.get('prompt') or payload.get('message') or ''
        customer_id = payload.get('customer_id') or 'CUST-001'
        session_id  = payload.get('session_id') or (
            getattr(context, 'session_id', None) or uuid.uuid4().hex)[:8]
        if not prompt:
            return {'error': "payload must include 'prompt'"}

        enriched = f"[Session ID: {session_id}] [Customer ID: {customer_id}] {prompt}"
        with tracer.trace_request(session_id, customer_id, prompt):
            response = _orchestrator()(enriched)

        state = _read_workflow_state(session_id) or {}
        text  = _strip_xml_tags(state.get('communication_agent', '') or str(response))
        flush_logs()
        return {'result': text, 'session_id': session_id, 'customer_id': customer_id,
                'trace_id': tracer.last_trace_id}

    app.run()


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else ''

    # Inside the AgentCore Runtime package (marker file next to this script)
    # the entry point is started without arguments -> serve HTTP.
    if not command and os.path.exists(os.path.join(_SRC_DIR, _RUNTIME_MARKER)):
        command = 'serve'

    if command == 'deploy':
        deploy_all()

    elif command == 'serve':
        run_serve()

    elif command == 'test':
        run_test_scenarios()

    elif command == 'chat':
        run_chat()

    elif command == 'invoke':
        if len(sys.argv) < 3:
            print('Usage: python src/agent_orchestrator.py invoke "<message>" [CUSTOMER_ID]')
            sys.exit(1)
        run_invoke(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "CUST-001")

    else:
        print("Usage:")
        print("  python src/agent_orchestrator.py deploy           # Deploy to AgentCore (Tasks 3-6)")
        print("  python src/agent_orchestrator.py test             # Run the 3 test scenarios locally")
        print("  python src/agent_orchestrator.py chat             # Interactive terminal chat")
        print("  python src/agent_orchestrator.py invoke \"<msg>\"   # Call the deployed runtime")
        print("  python src/agent_orchestrator.py serve            # HTTP server (used inside AgentCore Runtime)")
