# Final demo metric report utility
# Standard library only
import json
def report(tp,tn,fp,fn):
    if any(n<0 for n in (tp,tn,fp,fn)): raise ValueError("Counts must be nonnegative")
    def ratio(a,b): return a/b if b else 0.0
    return {"accuracy":ratio(tp+tn,tp+tn+fp+fn),"precision":ratio(tp,tp+fp),"recall":ratio(tp,tp+fn),"f1":ratio(2*tp,2*tp+fp+fn)}
if __name__=="__main__":
    result=report(7,34,1,2)
    print(json.dumps({"example":"illustrative counts","metrics":result},indent=2))
    assert abs(result["accuracy"]-41/44)<1e-9
