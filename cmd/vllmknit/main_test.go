package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/zhaizhoux/vllmknit/internal/vllm"
)

func TestCLIDemoVersionHelp(t *testing.T) {
	var out, errBuf bytes.Buffer
	if code := run([]string{"version"}, &out, &errBuf); code != 0 || !strings.Contains(out.String(), "vllmknit v") {
		t.Fatalf("version failed: code=%d", code)
	}
	out.Reset()
	if code := run([]string{"--help"}, &out, &errBuf); code != 0 || !strings.Contains(out.String(), "vllmknit tune") {
		t.Fatalf("help failed: code=%d", code)
	}
	out.Reset()
	if code := run([]string{"demo"}, &out, &errBuf); code != 0 {
		t.Fatalf("demo failed: code=%d err=%q", code, errBuf.String())
	}
	for _, want := range []string{"VM001", "VM003", "VM005", "100/100 (Grade A)"} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("demo missing %q:\n%s", want, out.String())
		}
	}
}

func TestCLILintAndTuneFlow(t *testing.T) {
	dir := t.TempDir()
	badFile := filepath.Join(dir, "broken.sh")
	_ = os.WriteFile(badFile, []byte(vllm.DemoBrokenCommand()), 0o644)

	var out, errBuf bytes.Buffer
	if code := run([]string{"lint", badFile, "--format", "json", "--fail-on", "high"}, &out, &errBuf); code != 1 {
		t.Fatalf("expected exit 1 on broken vLLM script, got %d", code)
	}
	if !strings.Contains(out.String(), `"NO_API_KEY"`) {
		t.Errorf("expected NO_API_KEY json:\n%s", out.String())
	}

	out.Reset()
	if code := run([]string{"tune", "--gpu", "a100-80", "--gpus", "2", "--workload", "rag", "--format", "json"}, &out, &errBuf); code != 0 {
		t.Fatalf("tune failed: code=%d err=%q", code, errBuf.String())
	}
	if !strings.Contains(out.String(), "--enable-prefix-caching") {
		t.Errorf("tune json missing prefix caching:\n%s", out.String())
	}

	if code := run(nil, &out, &errBuf); code != 2 {
		t.Fatalf("expected exit 2 on empty args, got %d", code)
	}
	if code := run([]string{"lint"}, &out, &errBuf); code != 2 {
		t.Fatalf("expected exit 2 on lint missing input, got %d", code)
	}
}
