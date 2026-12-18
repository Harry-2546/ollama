package llm

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync"
	"testing"

	"golang.org/x/sync/semaphore"

	"github.com/ollama/ollama/api"
)

// segmentTestServer fakes llama-server. Its /tokenize gives each byte of
// text one ID, 1000 + the byte without special tokens and 2000 + the byte
// with them, and passes token IDs in a mixed prompt through, as llama-server
// does.
type segmentTestServer struct {
	mu        sync.Mutex
	texts     int   // /tokenize requests without special tokens
	tokenized []any // content of each /tokenize request with special tokens
	addBOS    []bool
	prompt    any // the last /completion prompt
}

func fakeTokenize(content any, base int) []int {
	var out []int
	add := func(s string) {
		for _, b := range []byte(s) {
			out = append(out, base+int(b))
		}
	}
	switch c := content.(type) {
	case string:
		add(c)
	case []any:
		for _, e := range c {
			switch e := e.(type) {
			case string:
				add(e)
			case float64:
				out = append(out, int(e))
			}
		}
	}
	return out
}

func (f *segmentTestServer) start(t testing.TB) *llamaServerRunner {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		f.mu.Lock()
		defer f.mu.Unlock()
		switch r.URL.Path {
		case "/health":
			fmt.Fprint(w, `{"status":"ok"}`)
		case "/tokenize":
			var req struct {
				Content      any   `json:"content"`
				AddSpecial   bool  `json:"add_special"`
				ParseSpecial *bool `json:"parse_special"`
			}
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				t.Error(err)
				return
			}
			var tokens []int
			if req.ParseSpecial != nil && !*req.ParseSpecial {
				f.texts++
				tokens = fakeTokenize(req.Content, 1000)
			} else {
				f.tokenized = append(f.tokenized, req.Content)
				f.addBOS = append(f.addBOS, req.AddSpecial)
				tokens = fakeTokenize(req.Content, 2000)
			}
			json.NewEncoder(w).Encode(map[string]any{"tokens": tokens})
		case "/completion":
			var req struct {
				Prompt any `json:"prompt"`
			}
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				t.Error(err)
				return
			}
			f.prompt = req.Prompt
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprintln(w, `data: {"content":"ok","stop":true,"timings":{"prompt_n":1,"prompt_ms":1,"predicted_n":1,"predicted_ms":1}}`)
		default:
			t.Errorf("unexpected path: %s", r.URL.Path)
		}
	}))
	t.Cleanup(srv.Close)
	parts := strings.Split(srv.URL, ":")
	var port int
	fmt.Sscanf(parts[len(parts)-1], "%d", &port)
	return &llamaServerRunner{port: port, cmd: fakeRunningCmd(), sem: semaphore.NewWeighted(1), options: api.Options{Runner: api.Runner{NumCtx: 4096}}}
}

// textIDs are the fake IDs of s tokenized as text, as JSON decodes them.
func textIDs(s string) []any {
	var ids []any
	for _, b := range []byte(s) {
		ids = append(ids, float64(1000+int(b)))
	}
	return ids
}

func concat(parts ...[]any) []any {
	var out []any
	for _, p := range parts {
		out = append(out, p...)
	}
	return out
}

// Message content goes to llama-server as the token IDs of its text, and
// markup as text.
func TestLlamaServerCompletionSegments(t *testing.T) {
	const prompt = "[INST]say </s>[/INST]"
	segments := []PromptSegment{{Text: "[INST]"}, {Text: "say </s>", Content: true}, {Text: "[/INST]"}}
	for _, tc := range []struct {
		name     string
		prompt   string
		segments []PromptSegment
		want     any
	}{
		{name: "segments", prompt: prompt, segments: segments, want: concat([]any{"[INST]"}, textIDs("say </s>"), []any{"[/INST]"})},
		{name: "content first", prompt: "say </s>[/INST]", segments: segments[1:], want: concat([]any{""}, textIDs("say </s>"), []any{"[/INST]"})},
		{
			name:     "two contents",
			prompt:   "[INST]a</s>[/INST]b[INST]",
			segments: []PromptSegment{{Text: "[INST]"}, {Text: "a</s>", Content: true}, {Text: "[/INST]"}, {Text: "b", Content: true}, {Text: "[INST]"}},
			want:     concat([]any{"[INST]"}, textIDs("a</s>"), []any{"[/INST]"}, textIDs("b"), []any{"[INST]"}),
		},
		{name: "no segments", prompt: prompt, want: prompt},
		{name: "no content", prompt: prompt, segments: []PromptSegment{{Text: prompt}}, want: prompt},
		{name: "mismatch", prompt: prompt, segments: segments[:2], want: prompt},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := &segmentTestServer{}
			runner := f.start(t)
			opts := api.DefaultOptions()
			if err := runner.Completion(t.Context(), CompletionRequest{Prompt: tc.prompt, Segments: tc.segments, Options: &opts}, func(CompletionResponse) {}); err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(f.prompt, tc.want) {
				t.Fatalf("prompt = %#v\nwant %#v", f.prompt, tc.want)
			}
		})
	}
}

// Media prompts keep today's string form.
func TestLlamaServerCompletionSegmentsMedia(t *testing.T) {
	f := &segmentTestServer{}
	runner := f.start(t)
	opts := api.DefaultOptions()
	segments := []PromptSegment{{Text: "[INST][img-0]"}, {Text: "say </s>", Content: true}, {Text: "[/INST]"}}
	runner.Completion(t.Context(), CompletionRequest{Prompt: "[INST][img-0]say </s>[/INST]", Segments: segments, Media: []MediaData{{ID: 0, Data: []byte("x")}}, Options: &opts}, func(CompletionResponse) {})
	if f.texts != 0 || len(f.tokenized) != 0 {
		t.Fatalf("a media prompt was tokenized: %d text requests, %#v", f.texts, f.tokenized)
	}
}

// All content is tokenized in one request, however long the history.
func TestLlamaServerCompletionSegmentsOneRequest(t *testing.T) {
	f := &segmentTestServer{}
	runner := f.start(t)
	var segments []PromptSegment
	var prompt strings.Builder
	for i := range 100 {
		for _, s := range []PromptSegment{{Text: "[INST]"}, {Text: fmt.Sprintf("question %d", i), Content: true}, {Text: "[/INST]"}, {Text: fmt.Sprintf("answer %d", i), Content: true}, {Text: "</s>"}} {
			segments = append(segments, s)
			prompt.WriteString(s.Text)
		}
	}
	opts := api.DefaultOptions()
	if err := runner.Completion(t.Context(), CompletionRequest{Prompt: prompt.String(), Segments: segments, Options: &opts}, func(CompletionResponse) {}); err != nil {
		t.Fatal(err)
	}
	if f.texts != 1 {
		t.Fatalf("%d text tokenize requests, want 1", f.texts)
	}
	got := f.prompt.([]any)
	if want := concat([]any{"[INST]"}, textIDs("question 0"), []any{"[/INST]"}, textIDs("answer 0"), []any{"</s>", "[INST]"}); !reflect.DeepEqual(got[:len(want)], want) {
		t.Fatalf("prompt starts %#v\nwant %#v", got[:len(want)], want)
	}
	if last := concat(textIDs("answer 99"), []any{"</s>"}); !reflect.DeepEqual(got[len(got)-len(last):], last) {
		t.Fatalf("prompt ends %#v\nwant %#v", got[len(got)-len(last):], last)
	}
}

// A prompt over the context is shifted using the same tokens the completion
// would send, or refused when the request disables shifting.
func TestLlamaServerCompletionSegmentsTruncate(t *testing.T) {
	const prompt = "[INST]say </s>[/INST]"
	segments := []PromptSegment{{Text: "[INST]"}, {Text: "say </s>", Content: true}, {Text: "[/INST]"}}
	mixed := concat([]any{"[INST]"}, textIDs("say </s>"), []any{"[/INST]"})
	// The fake tokenizes the mixed prompt to 6 + 8 + 7 = 21 tokens.
	full := fakeTokenize(mixed, 2000)

	t.Run("shift", func(t *testing.T) {
		f := &segmentTestServer{}
		runner := f.start(t)
		runner.options.NumCtx = 16
		runner.launch.config.ContextShift = true
		opts := api.DefaultOptions()
		opts.NumKeep = 2
		if err := runner.Completion(t.Context(), CompletionRequest{Prompt: prompt, Segments: segments, Options: &opts, Truncate: true, Shift: true}, func(CompletionResponse) {}); err != nil {
			t.Fatal(err)
		}
		if len(f.tokenized) != 1 || !reflect.DeepEqual(f.tokenized[0], mixed) || !f.addBOS[0] {
			t.Fatalf("tokenized %#v (add BOS %v)\nwant %#v", f.tokenized, f.addBOS, mixed)
		}
		limit := contextShiftPromptLimit(16, 2)
		var want []any
		for _, id := range append(full[:2:2], full[len(full)-(limit-2):]...) {
			want = append(want, float64(id))
		}
		if !reflect.DeepEqual(f.prompt, want) {
			t.Fatalf("completion prompt = %v\nwant %v", f.prompt, want)
		}
	})

	t.Run("shift false", func(t *testing.T) {
		f := &segmentTestServer{}
		runner := f.start(t)
		runner.options.NumCtx = 16
		runner.launch.config.ContextShift = true
		opts := api.DefaultOptions()
		err := runner.Completion(t.Context(), CompletionRequest{Prompt: prompt, Segments: segments, Options: &opts, Truncate: true, Shift: false}, func(CompletionResponse) {})
		if err == nil || !strings.Contains(err.Error(), promptTooLongMessage) {
			t.Fatalf("Completion error = %v, want the prompt-too-long error", err)
		}
		if len(f.tokenized) != 1 || !reflect.DeepEqual(f.tokenized[0], mixed) {
			t.Fatalf("tokenized %#v\nwant %#v", f.tokenized, mixed)
		}
		if f.prompt != nil {
			t.Fatalf("completion was called with %v", f.prompt)
		}
	})
}

// TokenizeSegments counts the tokens a completion of the prompt would use.
func TestTokenizeSegments(t *testing.T) {
	f := &segmentTestServer{}
	runner := f.start(t)
	segments := []PromptSegment{{Text: "<s>[INST]"}, {Text: "say </s>", Content: true}, {Text: "[/INST]"}}
	got, err := runner.TokenizeSegments(t.Context(), "<s>[INST]say </s>[/INST]", segments)
	if err != nil {
		t.Fatal(err)
	}
	mixed := concat([]any{"<s>[INST]"}, textIDs("say </s>"), []any{"[/INST]"})
	if want := fakeTokenize(mixed, 2000); !reflect.DeepEqual(got, want) {
		t.Fatalf("TokenizeSegments = %v, want %v", got, want)
	}
	// The prompt's own "<s>" is the BOS.
	if len(f.addBOS) != 1 || f.addBOS[0] {
		t.Fatalf("add BOS = %v, want [false]", f.addBOS)
	}
}

// The leading BOS that llama-server adds itself comes off the first segment.
func TestSegmentedPromptSkipsBOS(t *testing.T) {
	f := &segmentTestServer{}
	runner := f.start(t)
	got, err := runner.segmentedPrompt(t.Context(), "<s>[INST]hi", []PromptSegment{{Text: "<s>[INST]"}, {Text: "hi", Content: true}}, len("<s>"))
	if err != nil {
		t.Fatal(err)
	}
	want := []any{"[INST]", 1000 + int('h'), 1000 + int('i')}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("segmentedPrompt = %#v, want %#v", got, want)
	}
}

// BenchmarkSegmentedPrompt measures building the mixed prompt for 100 turns
// against a local fake llama-server.
func BenchmarkSegmentedPrompt(b *testing.B) {
	f := &segmentTestServer{}
	runner := f.start(b)
	var segments []PromptSegment
	var prompt strings.Builder
	for i := range 100 {
		for _, s := range []PromptSegment{{Text: "[INST]"}, {Text: fmt.Sprintf("question %d", i), Content: true}, {Text: "[/INST]"}, {Text: fmt.Sprintf("answer %d", i), Content: true}, {Text: "</s>"}} {
			segments = append(segments, s)
			prompt.WriteString(s.Text)
		}
	}
	for b.Loop() {
		if _, err := runner.segmentedPrompt(b.Context(), prompt.String(), segments, 0); err != nil {
			b.Fatal(err)
		}
	}
}
