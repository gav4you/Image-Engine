package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"
)

// A job is one experiment on one kind of computer, for .github/workflows/lab.yml.
type job struct {
	Experiment string `json:"experiment"`
	System     string `json:"system"`
	Machine    string `json:"machine"`
}

// GitHub's newer Macs are often all taken, so the lab uses an Intel one. The processor of the new ones is in
// the Linux computer for ARM, too.
var machines = map[string]string{
	"Linux":   "ubuntu-latest",
	"Windows": "windows-latest",
	"Mac":     "macos-26-intel",
	"ARM":     "ubuntu-24.04-arm",
}

// planCommand prints the jobs that GitHub has to run, as JSON.
func planCommand(args []string) error {
	flags := flag.NewFlagSet("plan", flag.ExitOnError)
	only := flags.String("only", "", "this experiment")
	weekly := flags.Bool("weekly", false, "the experiments that say \"every week\"")
	changed := flags.Bool("changed", false, "the experiments with a result, and one of the files that standard input names")
	flags.Parse(args)
	all, err := records(os.DirFS(".."))
	if err != nil {
		return err
	}

	var wanted func(record) bool
	switch {
	case *only != "":
		one, err := find(all, *only)
		if err != nil {
			return err
		}
		wanted = func(r record) bool { return r.folder == one.folder }
	case *weekly:
		wanted = record.weekly
	case *changed:
		files, err := io.ReadAll(os.Stdin)
		if err != nil {
			return err
		}
		wanted = touched(strings.Fields(string(files)))
	default:
		return fmt.Errorf("plan needs -only EXP-051, -weekly or -changed")
	}
	out, err := json.Marshal(plan(all, wanted))
	fmt.Println(string(out))
	return err
}

// touched says whether one of the files, named from the root of the repository, belongs to an experiment
// that has a result already.
func touched(files []string) func(record) bool {
	return func(r record) bool {
		for _, file := range files {
			if !r.open() && strings.HasPrefix(file, "lab/experiments/"+r.folder+"/") {
				return true
			}
		}
		return false
	}
}

// plan returns a job for every system of the wanted experiments.
func plan(all []record, wanted func(record) bool) []job {
	jobs := []job{} // so that none is [] in JSON
	for _, r := range all {
		if !wanted(r) {
			continue
		}
		for _, system := range r.systems() {
			jobs = append(jobs, job{r.id(), system, machines[system]})
		}
	}
	return jobs
}
