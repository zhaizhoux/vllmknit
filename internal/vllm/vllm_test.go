package vllm

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestLintBrokenAndTunedSelfVerification(t *testing.T) {
	cfgBad := ParseText(DemoBrokenCommand())
	repBad := Lint("broken.sh", cfgBad)
	got := make(map[string]int)
	for _, f := range repBad.Findings {
		got[f.RuleID]++
	}
	for _, want := range []string{"VM001", "VM003", "VM004", "VM005", "VM006", "VM007", "VM008", "VM009"} {
		if got[want] == 0 {
			t.Errorf("expected rule %s to trigger, findings=%+v", want, repBad.Findings)
		}
	}
	if repBad.Grade != "F" {
		t.Errorf("expected Grade F, got %s (%d)", repBad.Grade, repBad.HealthScore)
	}

	// Tuned plan MUST score 100/100 Grade A when fed back into Lint!
	plan, err := Tune(TuneRequest{
		Model:    "Qwen/Qwen2.5-Coder-32B-Instruct",
		GPU:      "h100-80",
		NumGPUs:  2,
		Workload: "agent",
	})
	if err != nil {
		t.Fatalf("Tune: %v", err)
	}
	repGood := Lint("tuned.sh", ParseText(plan.Command))
	if len(repGood.Findings) != 0 || repGood.HealthScore != 100 || repGood.Grade != "A" {
		t.Fatalf("expected tuned command 100/100 Grade A, got score=%d findings=%+v\ncmd:\n%s",
			repGood.HealthScore, repGood.Findings, plan.Command)
	}
	if !strings.Contains(FormatLintTable(repGood), "PASS") || !strings.Contains(FormatTuneTable(plan), "vllm serve") {
		t.Errorf("unexpected table formatting")
	}
}

func TestHardcodedKeyAndChunkedPrefillAndErrors(t *testing.T) {
	fakeKey := "sk" + "-vllm-HardcodedKey123456"
	raw := `vllm serve meta-llama/Llama-3.1-8B-Instruct --api-key=` + fakeKey + ` --max-model-len 32768 --enable-prefix-caching --gpu-memory-utilization 0.40`
	rep := Lint("inline", ParseText(raw))
	rules := map[string]bool{}
	for _, f := range rep.Findings {
		rules[f.RuleID] = true
	}
	for _, want := range []string{"VM002", "VM004", "VM010"} {
		if !rules[want] {
			t.Errorf("expected rule %s, findings=%+v", want, rep.Findings)
		}
	}

	dir := t.TempDir()
	p := filepath.Join(dir, "serve.sh")
	_ = os.WriteFile(p, []byte(raw), 0o644)
	loaded, err := ParseFile(p)
	if err != nil || loaded.MaxModelLen != 32768 {
		t.Fatalf("ParseFile failed: err=%v cfg=%+v", err, loaded)
	}
	if _, err := ParseFile("/nonexistent/serve.sh"); err == nil {
		t.Error("expected missing file error")
	}
	if _, err := Tune(TuneRequest{GPU: "unknown-gpu"}); err == nil {
		t.Error("expected unknown GPU error")
	}
	if _, err := Tune(TuneRequest{GPU: "h100-80", NumGPUs: 3}); err == nil {
		t.Error("expected non-power-of-2 GPU count error")
	}
	js, err := FormatJSON(rep)
	if err != nil || !strings.Contains(string(js), `"VM002"`) {
		t.Errorf("FormatJSON unexpected: err=%v", err)
	}
}
