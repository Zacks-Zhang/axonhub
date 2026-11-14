package openai

import (
	"errors"
	"testing"

	"github.com/samber/lo"
	"github.com/stretchr/testify/require"

	"github.com/looplj/axonhub/llm"
	"github.com/looplj/axonhub/llm/streams"
)

func TestResponsesChatToolStreamRestorer_FragmentedCustomCallPerChoice(t *testing.T) {
	restorer := newResponsesChatToolStreamRestorer(
		map[string]responsesChatToolMapping{
			"axonhub_client_tool": {
				Kind:     responsesChatToolCustom,
				ChatName: "axonhub_client_tool",
				Name:     "exec",
			},
		},
		[]string{"thread_create", "axonhub_client_tool"},
	)

	first := &llm.Response{Choices: []llm.Choice{
		{
			Index: 0,
			Delta: &llm.Message{ToolCalls: []llm.ToolCall{
				{Index: 0, Function: llm.FunctionCall{Name: "thr"}},
				{Index: 1, Function: llm.FunctionCall{Name: "axonhub_client_", Arguments: `{"code`}},
			}},
		},
		{
			Index: 1,
			Delta: &llm.Message{ToolCalls: []llm.ToolCall{
				{Index: 0, Function: llm.FunctionCall{Name: "thr"}},
				{Index: 1, Function: llm.FunctionCall{Name: "axonhub_client_", Arguments: `{"code`}},
			}},
		},
	}}
	restorer.restore(first)
	require.Empty(t, first.Choices[0].Delta.ToolCalls)
	require.Empty(t, first.Choices[1].Delta.ToolCalls)

	second := &llm.Response{Choices: []llm.Choice{
		{
			Index: 0,
			Delta: &llm.Message{ToolCalls: []llm.ToolCall{
				{ID: "call_thread_0", Index: 0, Function: llm.FunctionCall{Name: "ead_create"}},
				{ID: "call_exec_0", Index: 1, Function: llm.FunctionCall{Name: "tool", Arguments: `":"go"}`}},
			}},
		},
		{
			Index: 1,
			Delta: &llm.Message{ToolCalls: []llm.ToolCall{
				{ID: "call_thread_1", Index: 0, Function: llm.FunctionCall{Name: "ead_create"}},
				{ID: "call_exec_1", Index: 1, Function: llm.FunctionCall{Name: "tool", Arguments: `":"python"}`}},
			}},
		},
	}}
	restorer.restore(second)

	for _, choice := range second.Choices {
		require.Len(t, choice.Delta.ToolCalls, 2)
		require.Equal(t, "thread_create", choice.Delta.ToolCalls[0].Function.Name)

		custom := choice.Delta.ToolCalls[1]
		require.Equal(t, llm.ToolTypeResponsesCustomTool, custom.Type)
		require.Equal(t, "call_exec_"+map[bool]string{true: "0", false: "1"}[choice.Index == 0], custom.ID)
		require.Equal(t, "exec", custom.ResponseCustomToolCall.Name)
		require.Equal(t, `{"code":"`+map[bool]string{true: "go", false: "python"}[choice.Index == 0]+`"}`, custom.ResponseCustomToolCall.Input)
	}
	require.Empty(t, restorer.flushBuffered())
}

func TestResponsesChatToolStreamRestorer_AbnormalFinishDoesNotReleaseOtherChoice(t *testing.T) {
	restorer := newResponsesChatToolStreamRestorer(nil, []string{"thread_create"})

	first := &llm.Response{Choices: []llm.Choice{
		{
			Index: 0,
			Delta: &llm.Message{ToolCalls: []llm.ToolCall{
				{Index: 0, Function: llm.FunctionCall{Name: "thr"}},
				{ID: "call_ready_0", Index: 1, Function: llm.FunctionCall{Name: "thread_create", Arguments: "{}"}},
			}},
		},
		{
			Index: 1,
			Delta: &llm.Message{ToolCalls: []llm.ToolCall{
				{Index: 0, Function: llm.FunctionCall{Name: "thr"}},
				{ID: "call_ready_1", Index: 1, Function: llm.FunctionCall{Name: "thread_create", Arguments: "{}"}},
			}},
		},
	}}
	restorer.restore(first)
	require.Empty(t, first.Choices[0].Delta.ToolCalls)
	require.Empty(t, first.Choices[1].Delta.ToolCalls)

	abnormal := &llm.Response{Choices: []llm.Choice{{
		Index:        1,
		FinishReason: lo.ToPtr("length"),
		Delta: &llm.Message{ToolCalls: []llm.ToolCall{
			{ID: "call_pending_1", Index: 0, Function: llm.FunctionCall{Name: "ead_create"}},
			{Index: 1, Function: llm.FunctionCall{Arguments: `{"done":true}`}},
		}},
	}}}
	restorer.restore(abnormal)

	require.Len(t, abnormal.Choices, 1)
	calls := abnormal.Choices[0].Delta.ToolCalls
	require.Len(t, calls, 2)
	require.Equal(t, "call_pending_1", calls[0].ID)
	require.Equal(t, "call_ready_1", calls[1].ID)
	require.Equal(t, `{}{"done":true}`, calls[1].Function.Arguments)

	flushed := restorer.flushBuffered()
	require.Len(t, flushed, 1)
	require.Equal(t, 0, flushed[0].Choices[0].Index)
	require.Len(t, flushed[0].Choices[0].Delta.ToolCalls, 2)
	require.Equal(t, "thr", flushed[0].Choices[0].Delta.ToolCalls[0].Function.Name)
	require.Equal(t, "call_ready_0", flushed[0].Choices[0].Delta.ToolCalls[1].ID)
}

func TestResponsesChatToolStreamRestorer_TracksFinishWithoutTools(t *testing.T) {
	restorer := newResponsesChatToolStreamRestorer(nil)
	restorer.restore(&llm.Response{Choices: []llm.Choice{{
		Index:        2,
		FinishReason: lo.ToPtr("stop"),
	}}})

	require.Empty(t, restorer.unfinishedChoiceIndexes())
	require.Empty(t, restorer.flushBuffered())
}

func TestResponsesChatToolFlushStream_SyntheticFinishCoversOnlyUnfinishedChoices(t *testing.T) {
	restorer := newResponsesChatToolStreamRestorer(nil)
	restorer.restore(&llm.Response{Choices: []llm.Choice{
		{Index: 0, Delta: &llm.Message{}},
		{Index: 1, FinishReason: lo.ToPtr("stop"), Delta: &llm.Message{}},
		{Index: 2, Delta: &llm.Message{}},
	}})

	stream := &responsesChatToolFlushStream{
		inner:        streams.SliceStream([]*llm.Response{llm.DoneResponse}),
		restorer:     restorer,
		strictFinish: true,
	}

	var unfinishedIndexes []int
	sawDone := false
	for stream.Next() {
		response := stream.Current()
		if response == llm.DoneResponse {
			sawDone = true
			continue
		}
		require.Len(t, response.Choices, 1)
		if response.Choices[0].FinishReason != nil {
			require.Equal(t, "stop", *response.Choices[0].FinishReason)
			unfinishedIndexes = append(unfinishedIndexes, response.Choices[0].Index)
		}
	}
	require.NoError(t, stream.Err())
	require.True(t, sawDone)
	require.Equal(t, []int{0, 2}, unfinishedIndexes)
}

func TestResponsesChatToolFlushStream_MissingFinishUsesToolCallsFinish(t *testing.T) {
	restorer := newResponsesChatToolStreamRestorer(nil, []string{"write_file"})
	callChunk := &llm.Response{Choices: []llm.Choice{{
		Index: 0,
		Delta: &llm.Message{ToolCalls: []llm.ToolCall{{
			ID: "call_write", Index: 0, Type: llm.ToolTypeFunction,
			Function: llm.FunctionCall{Name: "write_file", Arguments: `{"path":"report.md"}`},
		}}},
	}}}
	restorer.restore(callChunk)

	stream := &responsesChatToolFlushStream{
		inner:        stableResponsesChatStream(callChunk, llm.DoneResponse),
		restorer:     restorer,
		strictFinish: true,
	}

	var responses []*llm.Response
	for stream.Next() {
		responses = append(responses, stream.Current())
	}
	require.NoError(t, stream.Err())
	require.Len(t, responses, 3)

	calls := responses[0].Choices[0].Delta.ToolCalls
	require.Len(t, calls, 1)
	require.Equal(t, "call_write", calls[0].ID)
	require.Equal(t, `{"path":"report.md"}`, calls[0].Function.Arguments)
	require.Equal(t, "tool_calls", lo.FromPtr(responses[1].Choices[0].FinishReason))
	require.Same(t, llm.DoneResponse, responses[2])
}

func TestResponsesChatToolFlushStream_MissingFinishAcceptsExactToolNameThatPrefixesAnother(t *testing.T) {
	restorer := newResponsesChatToolStreamRestorer(nil, []string{"Task", "TaskOutput"})
	callChunk := &llm.Response{Choices: []llm.Choice{{
		Index: 0,
		Delta: &llm.Message{ToolCalls: []llm.ToolCall{{
			ID: "call_task", Index: 0, Type: llm.ToolTypeFunction,
			Function: llm.FunctionCall{Name: "Task", Arguments: `{"prompt":"inspect files"}`},
		}}},
	}}}
	restorer.restore(callChunk)

	stream := &responsesChatToolFlushStream{
		inner:        stableResponsesChatStream(callChunk, llm.DoneResponse),
		restorer:     restorer,
		strictFinish: true,
	}

	var responses []*llm.Response
	for stream.Next() {
		responses = append(responses, stream.Current())
	}
	require.NoError(t, stream.Err())

	var calls []llm.ToolCall
	var finishReason *string
	for _, response := range responses {
		for _, choice := range response.Choices {
			calls = append(calls, choice.Delta.ToolCalls...)
			if choice.FinishReason != nil {
				finishReason = choice.FinishReason
			}
		}
	}
	require.Len(t, calls, 1)
	require.Equal(t, "Task", calls[0].Function.Name)
	require.Equal(t, `{"prompt":"inspect files"}`, calls[0].Function.Arguments)
	require.Equal(t, "tool_calls", lo.FromPtr(finishReason))
	require.Same(t, llm.DoneResponse, responses[len(responses)-1])
}

func TestResponsesChatToolFlushStream_MissingFinishCompletesCustomCall(t *testing.T) {
	restorer := newResponsesChatToolStreamRestorer(map[string]responsesChatToolMapping{
		"functions__exec": {
			Kind: responsesChatToolCustom, ChatName: "functions__exec", Name: "exec", Namespace: "functions",
		},
	})
	callChunk := &llm.Response{Choices: []llm.Choice{{
		Index: 0,
		Delta: &llm.Message{ToolCalls: []llm.ToolCall{{
			ID: "call_exec", Index: 0, Type: llm.ToolTypeFunction,
			Function: llm.FunctionCall{Name: "functions__exec", Arguments: "printf 'hello'"},
		}}},
	}}}
	restorer.restore(callChunk)

	stream := &responsesChatToolFlushStream{
		inner:        stableResponsesChatStream(callChunk, llm.DoneResponse),
		restorer:     restorer,
		strictFinish: true,
	}

	var responses []*llm.Response
	for stream.Next() {
		responses = append(responses, stream.Current())
	}
	require.NoError(t, stream.Err())
	require.Len(t, responses, 3)

	calls := responses[0].Choices[0].Delta.ToolCalls
	require.Len(t, calls, 1)
	require.NotNil(t, calls[0].ResponseCustomToolCall)
	require.Equal(t, "exec", calls[0].ResponseCustomToolCall.Name)
	require.Equal(t, "functions", calls[0].ResponseCustomToolCall.Namespace)
	require.Equal(t, "printf 'hello'", calls[0].ResponseCustomToolCall.Input)
	require.Equal(t, "tool_calls", lo.FromPtr(responses[1].Choices[0].FinishReason))
}

func TestResponsesChatToolFlushStream_MissingFinishRejectsIncompleteCustomCall(t *testing.T) {
	for _, arguments := range []string{`{"input":"const p=`, `{}`} {
		t.Run(arguments, func(t *testing.T) {
			restorer := newResponsesChatToolStreamRestorer(map[string]responsesChatToolMapping{
				"functions__exec": {
					Kind: responsesChatToolCustom, ChatName: "functions__exec", Name: "exec", Namespace: "functions",
				},
			})
			restorer.restore(&llm.Response{Choices: []llm.Choice{{
				Index: 0,
				Delta: &llm.Message{ToolCalls: []llm.ToolCall{{
					ID: "call_exec", Index: 0, Type: llm.ToolTypeFunction,
					Function: llm.FunctionCall{Name: "functions__exec", Arguments: arguments},
				}}},
			}}})

			stream := &responsesChatToolFlushStream{
				inner:        stableResponsesChatStream(llm.DoneResponse),
				restorer:     restorer,
				strictFinish: true,
			}
			for stream.Next() {
				require.Nil(t, stream.Current().Choices[0].FinishReason)
			}
			require.ErrorIs(t, stream.Err(), llm.ErrStreamIncomplete)
		})
	}
}

func TestResponsesChatToolFlushStream_MissingFinishRejectsIncompleteCalls(t *testing.T) {
	tests := []struct {
		name string
		call llm.ToolCall
	}{
		{
			name: "truncated arguments",
			call: llm.ToolCall{
				ID: "call_truncated", Index: 0, Type: llm.ToolTypeFunction,
				Function: llm.FunctionCall{Name: "write_file", Arguments: `{"path":`},
			},
		},
		{
			name: "missing arguments",
			call: llm.ToolCall{
				ID: "call_empty", Index: 0, Type: llm.ToolTypeFunction,
				Function: llm.FunctionCall{Name: "write_file"},
			},
		},
		{
			name: "truncated name",
			call: llm.ToolCall{
				ID: "call_name", Index: 0, Type: llm.ToolTypeFunction,
				Function: llm.FunctionCall{Name: "write_f", Arguments: `{"path":"report.md"}`},
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			restorer := newResponsesChatToolStreamRestorer(nil, []string{"write_file"})
			restorer.restore(&llm.Response{Choices: []llm.Choice{{
				Index: 0,
				Delta: &llm.Message{ToolCalls: []llm.ToolCall{tt.call}},
			}}})

			stream := &responsesChatToolFlushStream{
				inner:        stableResponsesChatStream(),
				restorer:     restorer,
				strictFinish: true,
			}
			require.False(t, stream.Next())
			require.ErrorIs(t, stream.Err(), llm.ErrStreamIncomplete)
		})
	}
}

func TestResponsesChatToolFlushStream_DoesNotSynthesizeFinishAfterSourceError(t *testing.T) {
	restorer := newResponsesChatToolStreamRestorer(nil, []string{"write_file"})
	restorer.restore(&llm.Response{Choices: []llm.Choice{{
		Index: 0,
		Delta: &llm.Message{ToolCalls: []llm.ToolCall{{
			ID: "call_write", Index: 0, Type: llm.ToolTypeFunction,
			Function: llm.FunctionCall{Name: "write_file", Arguments: `{"path":"report.md"}`},
		}}},
	}}})
	sourceErr := errors.New("upstream read failed")
	stream := &responsesChatToolFlushStream{
		inner:        failedResponsesChatStream{err: sourceErr},
		restorer:     restorer,
		strictFinish: true,
	}

	require.False(t, stream.Next())
	require.ErrorIs(t, stream.Err(), sourceErr)
}

func TestResponsesChatToolFlushStream_DoesNotSynthesizeFinishWhenDonePrecedesSourceError(t *testing.T) {
	restorer := newResponsesChatToolStreamRestorer(nil, []string{"write_file"})
	callChunk := &llm.Response{Choices: []llm.Choice{{
		Index: 0,
		Delta: &llm.Message{ToolCalls: []llm.ToolCall{{
			ID: "call_write", Index: 0, Type: llm.ToolTypeFunction,
			Function: llm.FunctionCall{Name: "write_file", Arguments: `{"path":"report.md"}`},
		}}},
	}}}
	restorer.restore(callChunk)

	sourceErr := errors.New("upstream read failed after done")
	stream := &responsesChatToolFlushStream{
		inner: &responsesChatStreamWithError{
			items: []*llm.Response{callChunk, llm.DoneResponse},
			err:   sourceErr,
		},
		restorer:     restorer,
		strictFinish: true,
	}

	var responses []*llm.Response
	for stream.Next() {
		responses = append(responses, stream.Current())
	}
	require.ErrorIs(t, stream.Err(), sourceErr)
	require.Equal(t, []*llm.Response{callChunk}, responses)
}

func stableResponsesChatStream(responses ...*llm.Response) streams.Stream[*llm.Response] {
	return streams.MapErr(streams.SliceStream(responses), func(response *llm.Response) (*llm.Response, error) {
		return response, nil
	})
}

type failedResponsesChatStream struct {
	err error
}

func (s failedResponsesChatStream) Next() bool             { return false }
func (s failedResponsesChatStream) Current() *llm.Response { return nil }
func (s failedResponsesChatStream) Err() error             { return s.err }
func (s failedResponsesChatStream) Close() error           { return nil }

type responsesChatStreamWithError struct {
	items []*llm.Response
	index int
	err   error
}

func (s *responsesChatStreamWithError) Next() bool {
	if s.index >= len(s.items) {
		return false
	}
	s.index++
	return true
}

func (s *responsesChatStreamWithError) Current() *llm.Response {
	if s.index == 0 {
		return nil
	}
	return s.items[s.index-1]
}

func (s *responsesChatStreamWithError) Err() error { return s.err }
func (s *responsesChatStreamWithError) Close() error {
	return nil
}
