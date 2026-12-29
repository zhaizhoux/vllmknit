package vllm

import (
	"encoding/json"
	"fmt"
	"strings"
)

// FormatLintTable renders a crisp terminal vLLM serving audit report.
func FormatLintTable(r *LintReport) string {
	var b strings.Builder
	fmt.Fprintf(&b, "vllmknit — vLLM Production Serving Config Linter & Optimizer\n")
	fmt.Fprintf(&b, "============================================================\n")
	model := r.Config.Model
	if model == "" {
		model = "(unspecified)"
	}
	fmt.Fprintf(&b, "Source       : %s | model=%s\n", r.Source, model)
	fmt.Fprintf(&b, "Health Score : %d/100 (Grade %s) | HIGH=%d MEDIUM=%d LOW=%d\n",
		r.HealthScore, r.Grade, r.HighCount, r.MediumCount, r.LowCount)

	if len(r.Findings) == 0 {
		b.WriteString("\nPASS — vLLM serving command is hardened and optimized for production.\n")
		return b.String()
	}

	b.WriteString("\nFindings\n------------------------------------------------------------\n")
	for _, f := range r.Findings {
		fmt.Fprintf(&b, "  [%-6s] %-5s %-23s (%s)\n", f.Severity, f.RuleID, f.Kind, f.Flag)
		fmt.Fprintf(&b, "          %s\n", f.Detail)
		fmt.Fprintf(&b, "          Fix: %s\n", f.Suggestion)
	}
	return b.String()
}

// FormatTuneTable renders a tuned production vLLM launch plan.
func FormatTuneTable(p *TunePlan) string {
	var b strings.Builder
	fmt.Fprintf(&b, "vllmknit — Recommended Production Launch Command\n")
	fmt.Fprintf(&b, "============================================================\n")
	fmt.Fprintf(&b, "Target : %s | %dx %s (%d GB VRAM) | workload=%s\n\n",
		p.Model, p.NumGPUs, p.GPU, p.TotalVRAMGB, p.Workload)
	b.WriteString(p.Command)
	b.WriteString("\n\nRationale:\n")
	for _, n := range p.Notes {
		fmt.Fprintf(&b, "  - %s\n", n)
	}
	return b.String()
}

// FormatJSON marshals any struct to indented JSON.
func FormatJSON(v any) ([]byte, error) {
	return json.MarshalIndent(v, "", "  ")
}
