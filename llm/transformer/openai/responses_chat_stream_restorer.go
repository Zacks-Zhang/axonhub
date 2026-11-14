package openai

import (
	"encoding/json"
	"fmt"
	"maps"
	"sort"
	"strings"

	"github.com/looplj/axonhub/llm"
	"github.com/looplj/axonhub/llm/streams"
	responsesapi "github.com/looplj/axonhub/llm/transformer/openai/responses"
)

type responsesChatToolChoiceState struct {
	finished bool
	byIndex  map[int]responsesChatToolMapping
	pending  map[int]llm.ToolCall
	ready    map[int]llm.ToolCall
	plain    map[int]struct{}
	observed map[int]llm.ToolCall
}

type responsesChatToolStreamRestorer struct {
	mappings map[string]responsesChatToolMapping
	catalog  map[string]struct{}
	prefixes *chatNamePrefixTree
	choices  map[int]*responsesChatToolChoiceState
}

type chatNamePrefixTree struct {
	children map[byte]*chatNamePrefixTree
}

// newResponsesChatToolStreamRestorer creates state for restoring fragmented Chat calls.
func newResponsesChatToolStreamRestorer(
	mappings map[string]responsesChatToolMapping,
	catalogs ...[]string,
) *responsesChatToolStreamRestorer {
	restorer := &responsesChatToolStreamRestorer{
		mappings: mappings,
		catalog:  map[string]struct{}{},
		prefixes: &chatNamePrefixTree{children: map[byte]*chatNamePrefixTree{}},
		choices:  map[int]*responsesChatToolChoiceState{},
	}
	for _, catalog := range catalogs {
		for _, name := range catalog {
			restorer.catalog[name] = struct{}{}
			restorer.prefixes.insert(name)
		}
	}
	for chatName, mapping := range mappings {
		if !mapping.HistoryOnly {
			restorer.prefixes.insert(chatName)
		}
	}
	return restorer
}

func (r *responsesChatToolStreamRestorer) choiceState(choiceIndex int) *responsesChatToolChoiceState {
	state, ok := r.choices[choiceIndex]
	if !ok {
		state = &responsesChatToolChoiceState{
			byIndex:  map[int]responsesChatToolMapping{},
			pending:  map[int]llm.ToolCall{},
			ready:    map[int]llm.ToolCall{},
			plain:    map[int]struct{}{},
			observed: map[int]llm.ToolCall{},
		}
		r.choices[choiceIndex] = state
	}
	return state
}

func (tree *chatNamePrefixTree) insert(name string) {
	current := tree
	for i := range len(name) {
		if current.children == nil {
			current.children = map[byte]*chatNamePrefixTree{}
		}
		child, exists := current.children[name[i]]
		if !exists {
			child = &chatNamePrefixTree{}
			current.children[name[i]] = child
		}
		current = child
	}
}

func (tree *chatNamePrefixTree) hasLongerName() bool {
	return tree != nil && len(tree.children) > 0
}

// responsesChatToolFlushStream releases tool calls the restorer still buffers
// when the upstream stream ends without the finish chunk that would normally
// release them. Without this, providers that omit finish_reason (or emit
// [DONE] in its place) would silently drop every buffered call.
type responsesChatToolFlushStream struct {
	inner        streams.Stream[*llm.Response]
	restorer     *responsesChatToolStreamRestorer
	buffer       []*llm.Response
	current      *llm.Response
	flushed      bool
	strictFinish bool
	err          error
	deferredDone *llm.Response
}

func (s *responsesChatToolFlushStream) Next() bool {
	for {
		if len(s.buffer) > 0 {
			s.popBuffered()
			return true
		}
		if s.err != nil {
			s.current = nil
			return false
		}

		if !s.inner.Next() {
			s.current = nil
			sourceErr := s.inner.Err()
			if sourceErr != nil {
				return false
			}
			if s.syntheticFinishIfNeeded() {
				if s.deferredDone != nil {
					s.buffer = append(s.buffer, s.deferredDone)
					s.deferredDone = nil
				}
				s.popBuffered()
				return true
			}
			if s.err != nil {
				return false
			}
			if s.deferredDone != nil {
				s.buffer = append(s.buffer, s.deferredDone)
				s.deferredDone = nil
				s.popBuffered()
				return true
			}
			if !s.strictFinish && !s.flushed {
				s.flushed = true
				s.buffer = s.restorer.flushBuffered()
				if len(s.buffer) > 0 {
					s.popBuffered()
					return true
				}
			}
			return false
		}

		current := s.inner.Current()
		if s.deferredDone != nil {
			continue
		}
		if !s.flushed && (current == llm.DoneResponse || (current != nil && current.Object == "[DONE]")) {
			if s.strictFinish {
				s.deferredDone = current
				continue
			}
			if flushed := s.restorer.flushBuffered(); len(flushed) > 0 {
				s.flushed = true
				s.buffer = append(flushed, current)
				s.popBuffered()
				return true
			}
		}

		s.current = current
		return true
	}
}

func (s *responsesChatToolFlushStream) popBuffered() {
	s.current = s.buffer[0]
	s.buffer = s.buffer[1:]
}

func (s *responsesChatToolFlushStream) syntheticFinishIfNeeded() bool {
	if !s.strictFinish || s.flushed {
		return false
	}
	choiceIndexes := s.restorer.unfinishedChoiceIndexes()
	if len(choiceIndexes) == 0 {
		return false
	}
	s.flushed = true

	// A missing Chat finish marker is ambiguous, but several OpenAI-compatible
	// providers omit it after a complete stream. Release only calls whose
	// identity and arguments are demonstrably complete; otherwise surface an
	// incomplete stream instead of turning a truncated call into a successful
	// response.
	flushed, err := s.restorer.flushBufferedIfComplete(choiceIndexes)
	if err != nil {
		s.err = err
		return false
	}
	flushedChoices := make(map[int]bool, len(flushed))
	for _, response := range flushed {
		for _, choice := range response.Choices {
			if choice.Delta != nil && len(choice.Delta.ToolCalls) > 0 {
				flushedChoices[choice.Index] = true
			}
		}
	}
	s.buffer = append(s.buffer, flushed...)
	for _, choiceIndex := range choiceIndexes {
		finishReason := "stop"
		if flushedChoices[choiceIndex] || s.restorer.choiceHasToolCalls(choiceIndex) {
			finishReason = "tool_calls"
		}
		s.buffer = append(s.buffer, &llm.Response{
			Object: "chat.completion.chunk",
			Choices: []llm.Choice{{
				Index: choiceIndex, Delta: &llm.Message{}, FinishReason: &finishReason,
			}},
		})
	}
	return true
}

func (s *responsesChatToolFlushStream) Current() *llm.Response { return s.current }

func (s *responsesChatToolFlushStream) Err() error {
	if s.err != nil {
		return s.err
	}
	return s.inner.Err()
}

func (s *responsesChatToolFlushStream) Close() error { return s.inner.Close() }

// restore restores specialized calls and tracks their names across stream chunks.
// All call state is scoped to the choice index supplied by the provider.
func (r *responsesChatToolStreamRestorer) restore(response *llm.Response) {
	if response == nil {
		return
	}
	for i := range response.Choices {
		choice := &response.Choices[i]
		state := r.choiceState(choice.Index)
		if response.Choices[i].FinishReason != nil {
			state.finished = true
		}
		message := choice.Delta
		if message == nil {
			message = choice.Message
		}
		if message != nil {
			for _, call := range message.ToolCalls {
				state.observeCall(call)
			}
		}
	}
	if len(r.mappings) == 0 && len(r.catalog) == 0 {
		return
	}
	for i := range response.Choices {
		choice := &response.Choices[i]
		abnormalFinish := choice.FinishReason != nil && responsesapi.IsAbnormalChatFinishReason(*choice.FinishReason)
		message := choice.Delta
		if message == nil {
			message = choice.Message
		}
		state := r.choiceState(choice.Index)
		if message != nil {
			incoming := message.ToolCalls
			message.ToolCalls = make([]llm.ToolCall, 0, len(incoming))
			for j := range incoming {
				call := incoming[j]
				if buffered, ok := state.ready[call.Index]; ok {
					name := buffered.Function.Name
					call = mergeResponsesChatToolCallFragments(buffered, call)
					call.Function.Name = name
					state.ready[call.Index] = call
					continue
				}
				if mapping, ok := state.byIndex[call.Index]; ok {
					call.Function.Name = mapping.ChatName
					message.ToolCalls = append(message.ToolCalls, call)
					continue
				}
				if _, ok := state.plain[call.Index]; ok {
					message.ToolCalls = append(message.ToolCalls, call)
					continue
				}

				currentName := call.Function.Name
				if pending, ok := state.pending[call.Index]; ok {
					call = mergeResponsesChatToolCallFragments(pending, call)
					mergedNameValid := r.isKnownName(call.Function.Name) || r.isPotentialKnownName(call.Function.Name)
					currentNameValid := currentName != "" && (r.isKnownName(currentName) || r.isPotentialKnownName(currentName))
					if !mergedNameValid && currentNameValid {
						call.Function.Name = currentName
					}
				}
				potentialLongerName := r.isPotentialKnownName(call.Function.Name)
				if mapping, ok := resolveResponsesChatToolMapping(r.mappings, call.Function.Name); ok && !mapping.HistoryOnly {
					if call.ID == "" || potentialLongerName {
						state.pending[call.Index] = call
						continue
					}
					state.byIndex[call.Index] = mapping
					delete(state.pending, call.Index)
					state.ready[call.Index] = call
					continue
				}
				if _, exact := r.catalog[call.Function.Name]; exact && call.ID != "" && !potentialLongerName {
					delete(state.pending, call.Index)
					state.plain[call.Index] = struct{}{}
					state.ready[call.Index] = call
					continue
				}
				if call.ID == "" || potentialLongerName {
					state.pending[call.Index] = call
					continue
				}
				delete(state.pending, call.Index)
				state.plain[call.Index] = struct{}{}
				state.ready[call.Index] = call
			}
			if !abnormalFinish {
				r.releaseReady(state, message, false)
			}
		}

		if choice.FinishReason != nil {
			if abnormalFinish {
				// Abnormal finishes truncate only the in-flight call: buffered
				// calls whose identity and arguments already arrived stay
				// consistent with the non-streaming conversion, which keeps
				// every complete call. Drop only pending fragments.
				clear(state.pending)
				if len(state.ready) > 0 {
					if message == nil {
						message = &llm.Message{}
						choice.Delta = message
					}
					r.releaseReady(state, message, true)
				}
			} else {
				if message == nil {
					message = &llm.Message{}
					choice.Delta = message
				}
				for index, call := range state.pending {
					if mapping, ok := r.mappings[call.Function.Name]; ok && !mapping.HistoryOnly {
						state.byIndex[index] = mapping
					} else {
						state.plain[index] = struct{}{}
					}
					state.ready[index] = call
				}
				clear(state.pending)
				r.releaseReady(state, message, true)
			}
		}
		if message != nil {
			restoreResponsesChatMessage(message, r.mappings, false)
		}
	}
}

// flushBufferedIfComplete validates calls observed for choices that are about
// to receive a synthetic finish, then releases any still-buffered fragments. A
// clean EOF is not enough to prove that a tool call was complete: function
// arguments and tool-search arguments must be valid JSON, and a tool name
// cannot still be a prefix of a declared name.
func (r *responsesChatToolStreamRestorer) flushBufferedIfComplete(choiceIndexes []int) ([]*llm.Response, error) {
	if err := r.validateObservedCalls(choiceIndexes); err != nil {
		return nil, err
	}
	return r.flushBuffered(), nil
}

func (r *responsesChatToolStreamRestorer) validateObservedCalls(choiceIndexes []int) error {
	for _, choiceIndex := range choiceIndexes {
		state, ok := r.choices[choiceIndex]
		if !ok {
			continue
		}
		indexes := make([]int, 0, len(state.observed))
		for index := range state.observed {
			indexes = append(indexes, index)
		}
		sort.Ints(indexes)

		for _, index := range indexes {
			if err := r.validateObservedCall(state.observed[index]); err != nil {
				return fmt.Errorf("%w: choice %d tool call %d: %v", llm.ErrStreamIncomplete, choiceIndex, index, err)
			}
		}
	}
	return nil
}

func (r *responsesChatToolStreamRestorer) validateObservedCall(call llm.ToolCall) error {
	if call.ResponseCustomToolCall != nil {
		if strings.TrimSpace(call.ResponseCustomToolCall.Name) == "" {
			return fmt.Errorf("custom tool name is missing")
		}
		return nil
	}
	if call.ResponseToolSearchCall != nil {
		if !json.Valid([]byte(call.ResponseToolSearchCall.Arguments)) {
			return fmt.Errorf("tool search arguments are not complete JSON")
		}
		return nil
	}

	name := strings.TrimSpace(call.Function.Name)
	if name == "" {
		return fmt.Errorf("function name is missing")
	}
	mapping, mapped := resolveResponsesChatToolMapping(r.mappings, name)
	if mapped && !mapping.HistoryOnly && mapping.Kind == responsesChatToolCustom {
		// Custom tool input is freeform text, not function arguments JSON. The
		// adapter asks the model to wrap it as {"input":"..."}; when that wrapper
		// is present but malformed, the upstream stream stopped mid-payload and
		// the call must not be reported as a successful completion.
		if _, warn := responsesapi.UnwrapChatCustomInput(call.Function.Arguments); warn != "" {
			return fmt.Errorf("custom tool input is incomplete: %s", warn)
		}
		return nil
	}
	if !mapped && !r.isKnownName(name) && r.isPotentialKnownName(name) {
		return fmt.Errorf("function name %q is truncated", name)
	}
	if !json.Valid([]byte(call.Function.Arguments)) {
		return fmt.Errorf("function arguments are not complete JSON")
	}
	return nil
}

// flushBuffered releases every call still held when the upstream stream ends
// without a finish chunk that would normally release it. Providers that omit
// finish_reason (or emit [DONE] in its place) would otherwise silently lose
// each buffered call. Results retain their original choice index.
func (r *responsesChatToolStreamRestorer) flushBuffered() []*llm.Response {
	if len(r.choices) == 0 {
		return nil
	}

	choiceIndexes := make([]int, 0, len(r.choices))
	for choiceIndex := range r.choices {
		choiceIndexes = append(choiceIndexes, choiceIndex)
	}
	sort.Ints(choiceIndexes)

	responses := make([]*llm.Response, 0, len(choiceIndexes))
	for _, choiceIndex := range choiceIndexes {
		state := r.choices[choiceIndex]
		indexes := make([]int, 0, len(state.pending)+len(state.ready))
		for index := range state.ready {
			indexes = append(indexes, index)
		}
		for index := range state.pending {
			if _, buffered := state.ready[index]; !buffered {
				indexes = append(indexes, index)
			}
		}
		if len(indexes) == 0 {
			continue
		}
		sort.Ints(indexes)

		calls := make([]llm.ToolCall, 0, len(indexes))
		for _, index := range indexes {
			call, buffered := state.ready[index]
			if !buffered {
				call = state.pending[index]
			}
			delete(state.ready, index)
			delete(state.pending, index)
			calls = append(calls, call)
		}
		message := &llm.Message{ToolCalls: calls}
		restoreResponsesChatMessage(message, r.mappings, false)
		responses = append(responses, &llm.Response{
			Choices: []llm.Choice{{
				Index: choiceIndex,
				Delta: message,
			}},
		})
	}
	if len(responses) == 0 {
		return nil
	}
	return responses
}

// unfinishedChoiceIndexes returns every observed choice that lacks a finish
// marker. A stream with no observed choices still emits choice zero because
// Chat Completions defines that as the default single-choice stream.
func (r *responsesChatToolStreamRestorer) unfinishedChoiceIndexes() []int {
	if len(r.choices) == 0 {
		return []int{0}
	}

	choiceIndexes := make([]int, 0, len(r.choices))
	for choiceIndex, state := range r.choices {
		if !state.finished {
			choiceIndexes = append(choiceIndexes, choiceIndex)
		}
	}
	sort.Ints(choiceIndexes)
	return choiceIndexes
}

func (r *responsesChatToolStreamRestorer) choiceHasToolCalls(choiceIndex int) bool {
	state, ok := r.choices[choiceIndex]
	return ok && len(state.observed) > 0
}

// releaseReady starts observed calls in ascending index order. A provider that
// first introduces a lower index after a higher index was already released
// cannot be reordered without buffering every tool call until stream finish.
func (r *responsesChatToolStreamRestorer) releaseReady(
	state *responsesChatToolChoiceState,
	message *llm.Message,
	force bool,
) {
	minPending := 0
	hasPending := false
	for index := range state.pending {
		if hasPending && index >= minPending {
			continue
		}
		minPending = index
		hasPending = true
	}

	readyIndexes := make([]int, 0, len(state.ready))
	for index := range state.ready {
		if force || !hasPending || index < minPending {
			readyIndexes = append(readyIndexes, index)
		}
	}
	sort.Ints(readyIndexes)
	for _, index := range readyIndexes {
		message.ToolCalls = append(message.ToolCalls, state.ready[index])
		delete(state.ready, index)
	}
}

// isKnownName reports whether a name exactly identifies a declared callable tool.
func (r *responsesChatToolStreamRestorer) isKnownName(name string) bool {
	if mapping, ok := resolveResponsesChatToolMapping(r.mappings, name); ok && !mapping.HistoryOnly {
		return true
	}
	_, ok := r.catalog[name]
	return ok
}

// isPotentialKnownName reports whether a partial name can become a declared tool name.
func (r *responsesChatToolStreamRestorer) isPotentialKnownName(name string) bool {
	current := r.prefixes
	for i := range len(name) {
		current = current.children[name[i]]
		if current == nil {
			return false
		}
	}
	return current.hasLongerName()
}

// observeCall accumulates Chat fragments for final completeness validation.
// Calls may be released to the client before the stream ends, so the buffered
// maps alone cannot prove that every call in the response was complete.
func (state *responsesChatToolChoiceState) observeCall(call llm.ToolCall) {
	previous, ok := state.observed[call.Index]
	if !ok {
		state.observed[call.Index] = call
		return
	}

	if call.ID != "" {
		previous.ID = call.ID
	}
	if call.Type != "" {
		previous.Type = call.Type
	}
	switch {
	case call.Function.Name == "":
	case previous.Function.Name == "":
		previous.Function.Name = call.Function.Name
	case call.Function.Name == previous.Function.Name:
	case strings.HasPrefix(call.Function.Name, previous.Function.Name):
		previous.Function.Name = call.Function.Name
	case strings.HasPrefix(previous.Function.Name, call.Function.Name):
	default:
		previous.Function.Name += call.Function.Name
	}
	previous.Function.Arguments += call.Function.Arguments
	if call.Function.Namespace != "" {
		previous.Function.Namespace = call.Function.Namespace
	}
	if len(call.TransformerMetadata) > 0 {
		if previous.TransformerMetadata == nil {
			previous.TransformerMetadata = map[string]any{}
		}
		maps.Copy(previous.TransformerMetadata, call.TransformerMetadata)
	}
	state.observed[call.Index] = previous
}

// mergeResponsesChatToolCallFragments accumulates identity, name, and arguments deltas.
func mergeResponsesChatToolCallFragments(pending, current llm.ToolCall) llm.ToolCall {
	merged := pending
	if current.ID != "" {
		merged.ID = current.ID
	}
	if current.Type != "" {
		merged.Type = current.Type
	}
	merged.Index = current.Index
	merged.Function.Name += current.Function.Name
	merged.Function.Arguments += current.Function.Arguments
	if current.Function.Namespace != "" {
		merged.Function.Namespace = current.Function.Namespace
	}
	if len(current.TransformerMetadata) > 0 {
		if merged.TransformerMetadata == nil {
			merged.TransformerMetadata = map[string]any{}
		}
		maps.Copy(merged.TransformerMetadata, current.TransformerMetadata)
	}
	return merged
}
