import json
nm = "node_modules/"
def rd(p): return open(nm + p).read()
plugins = ["@jspsych/plugin-html-button-response", "@jspsych/plugin-survey-html-form",
           "@jspsych/plugin-instructions", "@jspsych/plugin-html-keyboard-response",
           "@jspsych-contrib/plugin-pipe"]
js = rd("jspsych/dist/index.browser.min.js")
pjs = "\n".join(rd(p + "/dist/index.browser.min.js") for p in plugins)
for chunk in (js, pjs):
    assert "</script" not in chunk.lower()
seqs = json.dumps(json.load(open("sequences.json")))
s = open("experiment_src.html").read()
s = s.replace("/*@@JSPSYCH_CSS@@*/", rd("jspsych/css/jspsych.css"))
s = s.replace("/*@@JSPSYCH_JS@@*/", js).replace("/*@@PLUGINS_JS@@*/", pjs)
s = s.replace("/*@@SEQUENCES_JSON@@*/", seqs)
open("index.html", "w").write(s)
print("index.html", len(s) // 1024, "KB")
