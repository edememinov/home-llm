"""Defines the various LLM Backend Agents"""
from __future__ import annotations
from typing import Literal, List, Tuple, Any, Dict
import logging
import re

from homeassistant.components.conversation import ConversationInput, ConversationResult, ConversationEntity
from homeassistant.components.conversation.models import AbstractConversationAgent
from homeassistant.components import conversation
from homeassistant.config_entries import ConfigEntry, ConfigSubentry
from homeassistant.core import HomeAssistant
from homeassistant.const import CONF_LLM_HASS_API, MATCH_ALL
from homeassistant.exceptions import TemplateError, HomeAssistantError
from homeassistant.helpers import chat_session, intent, llm
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from custom_components.llama_conversation.utils import MalformedToolCallException, strip_thinking_blocks

from .entity import LocalLLMEntity, LocalLLMClient, LocalLLMConfigEntry
from .const import (
    CONF_CHAT_MODEL,
    CONF_PROMPT,
    CONF_REFRESH_SYSTEM_PROMPT,
    CONF_REMEMBER_CONVERSATION,
    CONF_REMEMBER_NUM_INTERACTIONS,
    CONF_MAX_TOOL_CALL_ITERATIONS,
    CONF_THINKING_PREFIX,
    CONF_THINKING_SUFFIX,
    CONF_ENABLE_PLAN_MODE,
    CONF_PLAN_MODE_REQUIRE_CONFIRMATION,
    CONF_PLAN_MODE_MAX_QUESTIONS,
    DEFAULT_PROMPT,
    DEFAULT_REFRESH_SYSTEM_PROMPT,
    DEFAULT_REMEMBER_CONVERSATION,
    DEFAULT_REMEMBER_NUM_INTERACTIONS,
    DEFAULT_MAX_TOOL_CALL_ITERATIONS,
    DEFAULT_THINKING_PREFIX,
    DEFAULT_THINKING_SUFFIX,
    DEFAULT_ENABLE_PLAN_MODE,
    DEFAULT_PLAN_MODE_REQUIRE_CONFIRMATION,
    DEFAULT_PLAN_MODE_MAX_QUESTIONS,
    DOMAIN,
)

_LOGGER = logging.getLogger(__name__)

PLAN_AUTOMATION_QUESTIONS = [
    "What should this automation accomplish?",
    "What should trigger it (state/event/time), and when exactly?",
    "Do you want any conditions before it runs? If none, say 'none'.",
    "What exact actions should run?",
    "Which entity IDs are involved?",
    "Any timing constraints, delays, cooldowns, or automation mode preference?",
]

PLAN_TEMPLATE_QUESTIONS = [
    "What type of Home Assistant template do you want (template sensor, binary_sensor, trigger template, etc.)?",
    "What should the template compute or output?",
    "Which entity IDs and attributes should it use?",
    "How should unknown or unavailable values be handled?",
    "Any formatting requirements for the output value/attributes?",
]

PLAN_START_RE = re.compile(r"\b(automation|template|yaml|jinja)\b", re.IGNORECASE)
PLAN_AUTOMATION_RE = re.compile(r"\bautomation\b", re.IGNORECASE)
PLAN_TEMPLATE_RE = re.compile(r"\btemplate|jinja\b", re.IGNORECASE)
PLAN_CANCEL_RE = re.compile(r"\b(cancel|stop|reset)\b", re.IGNORECASE)
PLAN_CONFIRM_RE = re.compile(r"\b(generate|create|output|produce|continue|proceed)\b.*\b(yaml|automation|template)\b|^generate yaml$", re.IGNORECASE)

async def async_setup_entry(hass: HomeAssistant, entry: LocalLLMConfigEntry, async_add_entities: AddConfigEntryEntitiesCallback) -> bool:
    """Set up Local LLM Conversation from a config entry."""

    for subentry in entry.subentries.values():
        if subentry.subentry_type != conversation.DOMAIN:
            continue

        if CONF_CHAT_MODEL not in subentry.data:
            _LOGGER.warning("Conversation subentry %s missing required config key %s, You must delete the model and re-create it.", subentry.subentry_id, CONF_CHAT_MODEL)
            continue

        # create one agent entity per conversation subentry
        agent_entity = LocalLLMAgent(hass, entry, subentry, entry.runtime_data)

        # make sure model is loaded
        await entry.runtime_data._async_load_model(dict(subentry.data))

        # register the agent entity
        async_add_entities([agent_entity], config_subentry_id=subentry.subentry_id,)

    return True

class LocalLLMAgent(ConversationEntity, AbstractConversationAgent, LocalLLMEntity):
    """Base Local LLM conversation agent."""

    def __init__(self, hass: HomeAssistant, entry: ConfigEntry, subentry: ConfigSubentry, client: LocalLLMClient) -> None:
        super().__init__(hass, entry, subentry, client)

        if subentry.data.get(CONF_LLM_HASS_API):
            self._attr_supported_features = (
                conversation.ConversationEntityFeature.CONTROL
            )

    async def async_added_to_hass(self) -> None:
        """When entity is added to Home Assistant."""
        await super().async_added_to_hass()
        conversation.async_set_agent(self.hass, self.entry, self)

    async def async_will_remove_from_hass(self) -> None:
        """When entity will be removed from Home Assistant."""
        conversation.async_unset_agent(self.hass, self.entry)
        await super().async_will_remove_from_hass()

    @property
    def supported_languages(self) -> list[str] | Literal["*"]:
        """Return a list of supported languages."""
        return MATCH_ALL

    def _plan_mode_state(self, conversation_id: str | None) -> Dict[str, Any]:
        store = self.hass.data.setdefault(DOMAIN, {}).setdefault("plan_mode_state", {})
        state_key = f"{self.entry_id}:{self.subentry_id}:{conversation_id or 'default'}"
        if state_key not in store:
            store[state_key] = {"active": False}
        return store[state_key]

    @staticmethod
    def _build_plan_questions(mode: str, max_questions: int) -> List[str]:
        base_questions = PLAN_TEMPLATE_QUESTIONS if mode == "template" else PLAN_AUTOMATION_QUESTIONS
        return base_questions[: max(2, min(max_questions, len(base_questions)))]

    @staticmethod
    def _build_plan_summary(state: Dict[str, Any]) -> str:
        mode = state.get("mode", "automation")
        questions = state.get("questions", [])
        answers = state.get("answers", [])
        summary_lines = [
            f"Plan mode summary for Home Assistant {mode} YAML:",
            "Use these confirmed requirements:",
        ]
        for question, answer in zip(questions, answers):
            summary_lines.append(f"- {question}")
            summary_lines.append(f"  Answer: {answer}")
        summary_lines.append("Return valid Home Assistant YAML only. Do not include markdown code fences.")
        return "\n".join(summary_lines)

    def _create_speech_response(self, language: str, speech: str, conversation_id: str | None) -> ConversationResult:
        intent_response = intent.IntentResponse(language=language)
        intent_response.async_set_speech(speech)
        return ConversationResult(response=intent_response, conversation_id=conversation_id)

    def _plan_mode_gate(
        self,
        user_input: ConversationInput,
        max_questions: int,
        require_confirmation: bool,
    ) -> tuple[ConversationResult | None, str | None]:
        state = self._plan_mode_state(user_input.conversation_id)
        text = (user_input.text or "").strip()
        text_lower = text.lower()

        if state.get("active") and PLAN_CANCEL_RE.search(text_lower):
            state.clear()
            state["active"] = False
            return self._create_speech_response(
                user_input.language,
                "Plan mode canceled. Tell me when you want to start planning again.",
                user_input.conversation_id,
            ), None

        if not state.get("active"):
            if not PLAN_START_RE.search(text_lower):
                return None, None

            mode = "template" if PLAN_TEMPLATE_RE.search(text_lower) else "automation"
            questions = self._build_plan_questions(mode, max_questions)
            state.clear()
            state.update(
                {
                    "active": True,
                    "mode": mode,
                    "questions": questions,
                    "answers": [],
                    "awaiting_confirmation": False,
                }
            )

            return self._create_speech_response(
                user_input.language,
                f"Plan mode enabled for {mode} YAML. {questions[0]}",
                user_input.conversation_id,
            ), None

        if state.get("awaiting_confirmation"):
            if require_confirmation and not PLAN_CONFIRM_RE.search(text_lower):
                return self._create_speech_response(
                    user_input.language,
                    "I have enough details. Reply with 'generate yaml' when you are ready for the final YAML.",
                    user_input.conversation_id,
                ), None

            plan_summary = self._build_plan_summary(state)
            state.clear()
            state["active"] = False
            return None, plan_summary

        answers = state.get("answers", [])
        questions = state.get("questions", [])
        answers.append(text)
        state["answers"] = answers

        if len(answers) < len(questions):
            next_question = questions[len(answers)]
            return self._create_speech_response(
                user_input.language,
                next_question,
                user_input.conversation_id,
            ), None

        state["awaiting_confirmation"] = True
        if require_confirmation:
            return self._create_speech_response(
                user_input.language,
                "I have all required details. Reply with 'generate yaml' and I will produce the final YAML.",
                user_input.conversation_id,
            ), None

        plan_summary = self._build_plan_summary(state)
        state.clear()
        state["active"] = False
        return None, plan_summary

    async def async_process(
        self, user_input: ConversationInput
    ) -> ConversationResult:
        """Process a sentence."""
        with (
            chat_session.async_get_chat_session(
                self.hass, user_input.conversation_id
            ) as session,
            conversation.async_get_chat_log(self.hass, session, user_input) as chat_log,
        ):
            raw_prompt = self.runtime_options.get(CONF_PROMPT, DEFAULT_PROMPT)
            refresh_system_prompt = self.runtime_options.get(CONF_REFRESH_SYSTEM_PROMPT, DEFAULT_REFRESH_SYSTEM_PROMPT)
            remember_conversation = self.runtime_options.get(CONF_REMEMBER_CONVERSATION, DEFAULT_REMEMBER_CONVERSATION)
            remember_num_interactions = self.runtime_options.get(CONF_REMEMBER_NUM_INTERACTIONS, DEFAULT_REMEMBER_NUM_INTERACTIONS)
            max_tool_call_iterations = self.runtime_options.get(CONF_MAX_TOOL_CALL_ITERATIONS, DEFAULT_MAX_TOOL_CALL_ITERATIONS)
            enable_plan_mode = self.runtime_options.get(CONF_ENABLE_PLAN_MODE, DEFAULT_ENABLE_PLAN_MODE)
            require_plan_confirmation = self.runtime_options.get(CONF_PLAN_MODE_REQUIRE_CONFIRMATION, DEFAULT_PLAN_MODE_REQUIRE_CONFIRMATION)
            plan_mode_max_questions = int(self.runtime_options.get(CONF_PLAN_MODE_MAX_QUESTIONS, DEFAULT_PLAN_MODE_MAX_QUESTIONS))
            llm_api: llm.APIInstance | None = None
            if self.runtime_options.get(CONF_LLM_HASS_API):
                try:
                    llm_api = await llm.async_get_api(
                        self.hass,
                        self.runtime_options[CONF_LLM_HASS_API],
                        llm_context=user_input.as_llm_context(DOMAIN)
                    )
                except HomeAssistantError as err:
                    _LOGGER.error("Error getting LLM API: %s", err)
                    intent_response = intent.IntentResponse(language=user_input.language)
                    intent_response.async_set_error(
                        intent.IntentResponseErrorCode.UNKNOWN,
                        f"Error preparing LLM API: {err}",
                    )
                    return ConversationResult(
                        response=intent_response, conversation_id=user_input.conversation_id
                    )
                
            # ensure this chat log has the LLM API instance
            chat_log.llm_api = llm_api

            if remember_conversation:
                message_history = chat_log.content[:]
            else:
                message_history = []

            # trim message history before processing if necessary
            if remember_num_interactions and len(message_history) > (remember_num_interactions * 2) + 1:
                new_message_history = [message_history[0]] # copy system prompt
                new_message_history.extend(message_history[1:][-(remember_num_interactions * 2):])
                message_history = new_message_history

            # re-generate prompt if necessary
            if len(message_history) == 0 or refresh_system_prompt:
                try:
                    system_prompt = conversation.SystemContent(content=self.client._generate_system_prompt(raw_prompt, llm_api, self.runtime_options))
                except TemplateError as err:
                    _LOGGER.error("Error rendering prompt: %s", err)
                    intent_response = intent.IntentResponse(language=user_input.language)
                    intent_response.async_set_error(
                        intent.IntentResponseErrorCode.UNKNOWN,
                        f"Sorry, I had a problem with my template: {err}",
                    )
                    return ConversationResult(
                        response=intent_response, conversation_id=user_input.conversation_id
                    )

                if len(message_history) == 0:
                    message_history.append(system_prompt)
                else:
                    message_history[0] = system_prompt

            if enable_plan_mode:
                plan_result, plan_summary = self._plan_mode_gate(
                    user_input,
                    plan_mode_max_questions,
                    require_plan_confirmation,
                )
                if plan_result is not None:
                    return plan_result
                if plan_summary:
                    message_history.append(conversation.UserContent(content=plan_summary))

            tool_calls: List[Tuple[llm.ToolInput, Any]] = []
            # if max tool calls is 0 then we expect to generate the response & tool call in one go
            for idx in range(max(1, max_tool_call_iterations)):
                _LOGGER.debug(f"Generating response for {user_input.text=}, iteration {idx+1}/{max_tool_call_iterations}")
                try:
                    generation_result = await self.client._async_generate(
                        message_history,
                        user_input.agent_id,
                        chat_log,
                        self.runtime_options,
                    )
                except Exception as err:
                    _LOGGER.exception("There was a problem talking to the backend")
                    intent_response = intent.IntentResponse(language=user_input.language)
                    intent_response.async_set_error(
                        intent.IntentResponseErrorCode.FAILED_TO_HANDLE,
                        f"Sorry, there was a problem talking to the backend: {repr(err)}",
                    )
                    return ConversationResult(
                        response=intent_response, conversation_id=user_input.conversation_id
                    )
                
                last_generation_had_tool_calls = False
                while True:
                    try:
                        message = await anext(generation_result)
                        message_history.append(message)
                        _LOGGER.debug("Added message to history: %s", message)
                        if message.role == "assistant":
                            if message.tool_calls and len(message.tool_calls) > 0:
                                last_generation_had_tool_calls = True
                            else:
                                last_generation_had_tool_calls = False
                    except StopAsyncIteration:
                        break
                    except MalformedToolCallException as err:
                        message_history.extend(err.as_tool_messages())
                        last_generation_had_tool_calls = True
                        _LOGGER.debug("Malformed tool call produced", exc_info=err)
                    except Exception as err:
                        _LOGGER.exception("There was a problem talking to the backend")
                        intent_response = intent.IntentResponse(language=user_input.language)
                        intent_response.async_set_error(
                            intent.IntentResponseErrorCode.FAILED_TO_HANDLE,
                            f"Sorry, there was a problem talking to the backend: {repr(err)}",
                        )
                        return ConversationResult(
                            response=intent_response, conversation_id=user_input.conversation_id
                        )

                # If not multi-turn, break after first tool call
                # also break if no tool calls were made
                if not last_generation_had_tool_calls:
                    break

                # return an error if we run out of attempt without succeeding
                if idx == max_tool_call_iterations - 1 and max_tool_call_iterations > 0:
                    intent_response = intent.IntentResponse(language=user_input.language)
                    intent_response.async_set_error(
                        intent.IntentResponseErrorCode.FAILED_TO_HANDLE,
                        f"Sorry, I ran out of attempts to handle your request",
                    )
                    return ConversationResult(
                        response=intent_response, conversation_id=user_input.conversation_id
                    )
                
            # generate intent response to Home Assistant
            intent_response = intent.IntentResponse(language=user_input.language)
            if len(tool_calls) > 0:
                str_tools = [f"{input.tool_name}({', '.join(str(x) for x in input.tool_args.values())})" for input, response in tool_calls]
                tools_str = '\n'.join(str_tools)
                intent_response.async_set_card(
                    title="Changes",
                    content=f"Ran the following tools:\n{tools_str}"
                )

            has_speech = False
            think_prefix = self.runtime_options.get(CONF_THINKING_PREFIX, DEFAULT_THINKING_PREFIX)
            think_suffix = self.runtime_options.get(CONF_THINKING_SUFFIX, DEFAULT_THINKING_SUFFIX)
            for i in range(1, len(message_history)):
                cur_msg = message_history[-1 * i]
                if isinstance(cur_msg, conversation.AssistantContent) and cur_msg.content:
                    sanitized_speech = strip_thinking_blocks(cur_msg.content, think_prefix, think_suffix)
                    if sanitized_speech:
                        intent_response.async_set_speech(sanitized_speech)
                        has_speech = True
                        break

            if not has_speech:
                intent_response.async_set_speech("I don't have anything to say right now")
                _LOGGER.debug(message_history)

            return ConversationResult(
                response=intent_response, conversation_id=user_input.conversation_id
            )
