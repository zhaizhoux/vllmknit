package vllm

import (
	"fmt"
	"os"
	"regexp"
	"strconv"
	"strings"
)

// Config models parsed vLLM serving flags and environment settings.
type Config struct {
	Model                string            `json:"model"`
	Host                 string            `json:"host,omitempty"`
	Port                 int               `json:"port,omitempty"`
	APIKey               string            `json:"api_key,omitempty"`
	HasEnvAPIKey         bool              `json:"has_env_api_key,omitempty"`
	TrustRemoteCode      bool              `json:"trust_remote_code,omitempty"`
	Revision             string            `json:"revision,omitempty"`
	GPUMemUtil           *float64          `json:"gpu_memory_utilization,omitempty"`
	MaxModelLen          int               `json:"max_model_len,omitempty"`
	TensorParallelSize   int               `json:"tensor_parallel_size,omitempty"`
	EnablePrefixCaching  bool              `json:"enable_prefix_caching,omitempty"`
	EnableChunkedPrefill bool              `json:"enable_chunked_prefill,omitempty"`
	EnableAutoToolChoice bool              `json:"enable_auto_tool_choice,omitempty"`
	ToolCallParser       string            `json:"tool_call_parser,omitempty"`
	SwapSpaceGB          *float64          `json:"swap_space_gb,omitempty"`
	Quantization         string            `json:"quantization,omitempty"`
	ExtraFlags           map[string]string `json:"extra_flags,omitempty"`
}

// Finding describes one vLLM serving security, reliability, or throughput issue (VM001-VM010).
type Finding struct {
	RuleID     string `json:"rule_id"`
	Kind       string `json:"kind"`
	Severity   string `json:"severity"` // HIGH, MEDIUM, LOW
	Flag       string `json:"flag"`
	Detail     string `json:"detail"`
	Suggestion string `json:"suggestion"`
}

// LintReport aggregates vLLM launch configuration audit results.
type LintReport struct {
	Source      string    `json:"source"`
	Config      Config    `json:"config"`
	HighCount   int       `json:"high_count"`
	MediumCount int       `json:"medium_count"`
	LowCount    int       `json:"low_count"`
	HealthScore int       `json:"health_score"`
	Grade       string    `json:"grade"`
	Findings    []Finding `json:"findings"`
}

// TuneRequest specifies target hardware, model, and serving workload.
type TuneRequest struct {
	Model    string
	GPU      string // rtx4090, l4, a10g, a100-40, a100-80, h100-80, h200-141
	NumGPUs  int
	Workload string // agent, rag, batch
}

// TunePlan returns a production-hardened vLLM launch command and rationale.
type TunePlan struct {
	Model       string   `json:"model"`
	GPU         string   `json:"gpu"`
	NumGPUs     int      `json:"num_gpus"`
	TotalVRAMGB int      `json:"total_vram_gb"`
	Workload    string   `json:"workload"`
	Command     string   `json:"command"`
	Notes       []string `json:"notes"`
}

var (
	reEnvRef     = regexp.MustCompile(`^\$\{?[A-Za-z_][A-Za-z0-9_]*\}?$`)
	reEnvAssign  = regexp.MustCompile(`\bVLLM_API_KEY\s*=\s*([^\s'"]+|'[^']*'|"[^"]*")`)
	gpuVRAMTable = map[string]int{
		"rtx4090":  24,
		"l4":       24,
		"a10g":     24,
		"a100-40":  40,
		"a100-80":  80,
		"h100-80":  80,
		"h200-141": 141,
	}
)

// ParseText extracts vLLM flags from a shell script, one-line CLI command, or Compose/K8s YAML snippet.
func ParseText(raw string) Config {
	cfg := Config{
		ExtraFlags: make(map[string]string),
	}

	// Detect VLLM_API_KEY environment variable assignments
	if m := reEnvAssign.FindStringSubmatch(raw); len(m) == 2 {
		val := strings.Trim(m[1], `"'`)
		cfg.HasEnvAPIKey = true
		if cfg.APIKey == "" {
			cfg.APIKey = val
		}
	}

	// Flatten backslash line continuations and YAML list prefixes
	cleaned := strings.ReplaceAll(raw, "\\\r\n", " ")
	cleaned = strings.ReplaceAll(cleaned, "\\\n", " ")
	tokens := tokenizeCommand(cleaned)

	for i := 0; i < len(tokens); i++ {
		tok := tokens[i]
		// Positional model after `vllm serve <model>`
		if tok == "serve" && i+1 < len(tokens) && !strings.HasPrefix(tokens[i+1], "-") {
			cfg.Model = tokens[i+1]
			i++
			continue
		}
		if !strings.HasPrefix(tok, "--") {
			continue
		}
		flagName := tok
		val := ""
		hasEq := false
		if eq := strings.IndexByte(tok, '='); eq > 0 {
			flagName = tok[:eq]
			val = tok[eq+1:]
			hasEq = true
		}

		nextVal := func() string {
			if hasEq {
				return val
			}
			if i+1 < len(tokens) && !strings.HasPrefix(tokens[i+1], "--") {
				i++
				return tokens[i]
			}
			return ""
		}

		switch flagName {
		case "--model":
			cfg.Model = nextVal()
		case "--host":
			cfg.Host = nextVal()
		case "--port":
			if n, err := strconv.Atoi(nextVal()); err == nil {
				cfg.Port = n
			}
		case "--api-key":
			cfg.APIKey = nextVal()
		case "--trust-remote-code":
			cfg.TrustRemoteCode = true
		case "--revision":
			cfg.Revision = nextVal()
		case "--gpu-memory-utilization":
			if f, err := strconv.ParseFloat(nextVal(), 64); err == nil {
				cfg.GPUMemUtil = &f
			}
		case "--max-model-len":
			if n, err := strconv.Atoi(nextVal()); err == nil {
				cfg.MaxModelLen = n
			}
		case "--tensor-parallel-size", "--tp":
			if n, err := strconv.Atoi(nextVal()); err == nil {
				cfg.TensorParallelSize = n
			}
		case "--enable-prefix-caching":
			cfg.EnablePrefixCaching = true
		case "--enable-chunked-prefill":
			cfg.EnableChunkedPrefill = true
		case "--enable-auto-tool-choice":
			cfg.EnableAutoToolChoice = true
		case "--tool-call-parser":
			cfg.ToolCallParser = nextVal()
		case "--swap-space":
			if f, err := strconv.ParseFloat(nextVal(), 64); err == nil {
				cfg.SwapSpaceGB = &f
			}
		case "--quantization":
			cfg.Quantization = nextVal()
		default:
			if hasEq {
				cfg.ExtraFlags[flagName] = val
			} else {
				cfg.ExtraFlags[flagName] = "true"
			}
		}
	}
	return cfg
}

func tokenizeCommand(s string) []string {
	var out []string
	var cur strings.Builder
	var quote byte
	for i := 0; i < len(s); i++ {
		c := s[i]
		if quote != 0 {
			if c == quote {
				quote = 0
			} else {
				cur.WriteByte(c)
			}
			continue
		}
		if c == '"' || c == '\'' {
			quote = c
			continue
		}
		if c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == ',' || c == '[' || c == ']' {
			if cur.Len() > 0 {
				out = append(out, cur.String())
				cur.Reset()
			}
			continue
		}
		cur.WriteByte(c)
	}
	if cur.Len() > 0 {
		out = append(out, cur.String())
	}
	return out
}

// ParseFile reads a vLLM script or YAML file and extracts its serving flags.
func ParseFile(path string) (Config, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return Config{}, fmt.Errorf("read %s: %w", path, err)
	}
	return ParseText(string(b)), nil
}

func isLoopbackHost(h string) bool {
	hl := strings.ToLower(strings.TrimSpace(h))
	return hl == "127.0.0.1" || hl == "localhost" || hl == "::1"
}

func isPowerOfTwo(n int) bool {
	return n > 0 && (n&(n-1)) == 0
}

// Lint audits a parsed vLLM Config against 10 production rules (VM001-VM010).
func Lint(source string, cfg Config) *LintReport {
	rep := &LintReport{
		Source: source,
		Config: cfg,
	}
	add := func(rule, kind, sev, flagName, detail, sug string) {
		rep.Findings = append(rep.Findings, Finding{
			RuleID:     rule,
			Kind:       kind,
			Severity:   sev,
			Flag:       flagName,
			Detail:     detail,
			Suggestion: sug,
		})
		switch sev {
		case "HIGH":
			rep.HighCount++
		case "MEDIUM":
			rep.MediumCount++
		case "LOW":
			rep.LowCount++
		}
	}

	// VM001 & VM002: API key authentication and secret hygiene
	if strings.TrimSpace(cfg.APIKey) == "" && !cfg.HasEnvAPIKey {
		if !isLoopbackHost(cfg.Host) {
			add("VM001", "NO_API_KEY", "HIGH", "--api-key",
				"vLLM OpenAI endpoint is exposed without `--api-key` or `VLLM_API_KEY` authentication.",
				"Pass `--api-key \"${VLLM_API_KEY}\"` or bind `--host 127.0.0.1` behind an authenticated gateway.")
		}
	} else if strings.TrimSpace(cfg.APIKey) != "" && !reEnvRef.MatchString(strings.TrimSpace(cfg.APIKey)) {
		add("VM002", "HARDCODED_API_KEY", "HIGH", "--api-key",
			"Literal API key is hardcoded directly in launch command/config instead of an `${ENV_VAR}` placeholder.",
			"Replace the literal key with `--api-key \"${VLLM_API_KEY}\"` and inject it from your secret manager.")
	}

	// VM003: --trust-remote-code without pinned --revision
	if cfg.TrustRemoteCode && strings.TrimSpace(cfg.Revision) == "" {
		add("VM003", "TRUST_REMOTE_UNPINNED", "HIGH", "--trust-remote-code",
			"`--trust-remote-code` executes Python from Hugging Face without a pinned `--revision <commit-sha>`.",
			"Pin an immutable commit SHA with `--revision <40-char-sha>` or disable `--trust-remote-code`.")
	}

	// VM004: Dangerous or wasteful GPU memory utilization
	if cfg.GPUMemUtil != nil {
		u := *cfg.GPUMemUtil
		if u > 0.94 {
			add("VM004", "DANGEROUS_GPU_MEM", "HIGH", "--gpu-memory-utilization",
				fmt.Sprintf("`--gpu-memory-utilization %.2f` leaves <6%% CUDA headroom and risks OOM crashes under peak KV-cache load.", u),
				"Use `0.88`-`0.92` for stable production serving.")
		} else if u < 0.50 {
			add("VM004", "UNDERUTILIZED_GPU_MEM", "MEDIUM", "--gpu-memory-utilization",
				fmt.Sprintf("`--gpu-memory-utilization %.2f` wastes over half of GPU VRAM available for KV cache.", u),
				"Raise `--gpu-memory-utilization` to `0.88`-`0.90` when running a dedicated GPU.")
		}
	}

	// VM005: Missing automatic prefix caching
	if !cfg.EnablePrefixCaching {
		add("VM005", "NO_PREFIX_CACHING", "MEDIUM", "--enable-prefix-caching",
			"Automatic Prefix Caching is disabled; multi-turn agent & RAG workloads recompute shared system prefixes every turn.",
			"Add `--enable-prefix-caching` for 50%-80% lower TTFT on repeated prefixes.")
	}

	// VM006: Unset max-model-len
	if cfg.MaxModelLen <= 0 {
		add("VM006", "UNSET_MAX_MODEL_LEN", "MEDIUM", "--max-model-len",
			"`--max-model-len` is unset; 128K-context models frequently OOM KV-cache allocation at startup.",
			"Explicitly cap `--max-model-len` (e.g. `16384` or `32768`) to match your VRAM budget.")
	}

	// VM007: Non-power-of-two tensor parallel size
	if cfg.TensorParallelSize > 1 && !isPowerOfTwo(cfg.TensorParallelSize) {
		add("VM007", "INVALID_TP_SIZE", "MEDIUM", "--tensor-parallel-size",
			fmt.Sprintf("`--tensor-parallel-size %d` is not a power of 2; standard GQA attention head counts fail divisibility.", cfg.TensorParallelSize),
			"Use a power-of-2 tensor parallel size (1, 2, 4, or 8).")
	}

	// VM008: Incomplete tool-calling configuration
	if cfg.EnableAutoToolChoice && strings.TrimSpace(cfg.ToolCallParser) == "" {
		add("VM008", "INCOMPLETE_TOOL_CALLING", "MEDIUM", "--tool-call-parser",
			"`--enable-auto-tool-choice` is set without `--tool-call-parser` (vLLM refuses to start).",
			"Add `--tool-call-parser hermes` (Qwen) or `--tool-call-parser llama3_json` (Llama 3).")
	} else if !cfg.EnableAutoToolChoice && strings.TrimSpace(cfg.ToolCallParser) != "" {
		add("VM008", "INCOMPLETE_TOOL_CALLING", "MEDIUM", "--enable-auto-tool-choice",
			fmt.Sprintf("`--tool-call-parser %s` is set without `--enable-auto-tool-choice`.", cfg.ToolCallParser),
			"Add `--enable-auto-tool-choice` so tool calls parse automatically.")
	}

	// VM009: Excessive CPU swap space
	if cfg.SwapSpaceGB != nil && *cfg.SwapSpaceGB > 16 {
		add("VM009", "SWAP_SPACE_BLOAT", "LOW", "--swap-space",
			fmt.Sprintf("`--swap-space %.0f` GB causes severe PCIe preemption stalls instead of fast backpressure.", *cfg.SwapSpaceGB),
			"Keep `--swap-space` at `4`-`8` GB and cap `--max-num-seqs`.")
	}

	// VM010: Missing chunked prefill on long-context deployments
	if cfg.MaxModelLen >= 16384 && !cfg.EnableChunkedPrefill {
		add("VM010", "NO_CHUNKED_PREFILL", "LOW", "--enable-chunked-prefill",
			fmt.Sprintf("Long context (`--max-model-len %d`) without `--enable-chunked-prefill` increases decode ITL jitter.", cfg.MaxModelLen),
			"Add `--enable-chunked-prefill` to interleave long prefills with active decode tokens.")
	}

	score := 100 - rep.HighCount*22 - rep.MediumCount*11 - rep.LowCount*5
	if score < 0 {
		score = 0
	}
	rep.HealthScore = score
	switch {
	case score >= 90:
		rep.Grade = "A"
	case score >= 80:
		rep.Grade = "B"
	case score >= 70:
		rep.Grade = "C"
	case score >= 55:
		rep.Grade = "D"
	default:
		rep.Grade = "F"
	}
	return rep
}

// Tune generates a production-hardened vLLM serve command tailored to hardware and workload.
func Tune(req TuneRequest) (*TunePlan, error) {
	if strings.TrimSpace(req.Model) == "" {
		req.Model = "Qwen/Qwen2.5-Coder-32B-Instruct"
	}
	gpuKey := strings.ToLower(strings.TrimSpace(req.GPU))
	if gpuKey == "" {
		gpuKey = "h100-80"
	}
	vramPerGPU, ok := gpuVRAMTable[gpuKey]
	if !ok {
		return nil, fmt.Errorf("unsupported GPU %q (use: rtx4090, l4, a10g, a100-40, a100-80, h100-80, h200-141)", req.GPU)
	}
	if req.NumGPUs <= 0 {
		req.NumGPUs = 1
	}
	if req.NumGPUs > 1 && !isPowerOfTwo(req.NumGPUs) {
		return nil, fmt.Errorf("--gpus must be a power of 2 (1, 2, 4, 8), got %d", req.NumGPUs)
	}
	wl := strings.ToLower(strings.TrimSpace(req.Workload))
	if wl == "" {
		wl = "agent"
	}

	totalVRAM := vramPerGPU * req.NumGPUs
	maxLen := 16384
	switch {
	case totalVRAM >= 140:
		maxLen = 65536
	case totalVRAM >= 80:
		maxLen = 32768
	case totalVRAM >= 40:
		maxLen = 16384
	default:
		maxLen = 8192
	}

	gpuUtil := "0.90"
	if wl == "batch" {
		gpuUtil = "0.92"
	}

	parser := "hermes"
	if strings.Contains(strings.ToLower(req.Model), "llama") {
		parser = "llama3_json"
	} else if strings.Contains(strings.ToLower(req.Model), "mistral") {
		parser = "mistral"
	}

	parts := []string{
		fmt.Sprintf("vllm serve %s", req.Model),
		"  --host 0.0.0.0 --port 8000",
		"  --api-key \"${VLLM_API_KEY}\"",
		fmt.Sprintf("  --tensor-parallel-size %d", req.NumGPUs),
		fmt.Sprintf("  --gpu-memory-utilization %s", gpuUtil),
		fmt.Sprintf("  --max-model-len %d", maxLen),
		"  --enable-prefix-caching",
		"  --enable-chunked-prefill",
	}
	notes := []string{
		fmt.Sprintf("Total VRAM: %d GB (%dx %s) -> capped --max-model-len=%d to prevent startup KV-cache OOM.", totalVRAM, req.NumGPUs, gpuKey, maxLen),
		"Enabled --enable-prefix-caching & --enable-chunked-prefill for low TTFT and smooth decode ITL.",
		"Injected --api-key \"${VLLM_API_KEY}\" from environment (zero hardcoded secrets).",
	}
	if wl == "agent" || wl == "rag" {
		parts = append(parts,
			"  --enable-auto-tool-choice",
			fmt.Sprintf("  --tool-call-parser %s", parser),
		)
		notes = append(notes, fmt.Sprintf("Enabled auto tool-calling with `--tool-call-parser %s` matched to model family.", parser))
	}

	return &TunePlan{
		Model:       req.Model,
		GPU:         gpuKey,
		NumGPUs:     req.NumGPUs,
		TotalVRAMGB: totalVRAM,
		Workload:    wl,
		Command:     strings.Join(parts, " \\\n"),
		Notes:       notes,
	}, nil
}

// DemoBrokenCommand returns a realistic insecure & unoptimized vLLM launch script.
func DemoBrokenCommand() string {
	return `vllm serve Qwen/Qwen2.5-Coder-32B-Instruct \
  --host 0.0.0.0 \
  --port 8000 \
  --trust-remote-code \
  --gpu-memory-utilization 0.98 \
  --tensor-parallel-size 3 \
  --enable-auto-tool-choice \
  --swap-space 32`
}
