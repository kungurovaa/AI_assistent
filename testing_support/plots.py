"""Render report graphics from measured metrics; no invented values."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; metrics=json.loads((ROOT/'testing_support/metrics.json').read_text(encoding='utf-8')); out=ROOT/'docs/testing_figures';out.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})

def paired(names,v1,v2,title,file):
    fig,ax=plt.subplots(figsize=(11,5.6)); x=np.arange(len(names)); w=.34
    bars=[ax.bar(x-w/2,v1,w,label='V1'),ax.bar(x+w/2,v2,w,label='V2')]
    for bb in bars: ax.bar_label(bb,fmt='%.1f%%',padding=3,fontsize=9)
    ax.set_xticks(x,names);ax.set_ylim(0,115);ax.set_ylabel('Доля, %');ax.set_title(title,pad=14);ax.legend(loc='upper left',ncol=2);ax.grid(axis='y',alpha=.25);ax.set_axisbelow(True);fig.tight_layout();fig.savefig(out/file,dpi=160,bbox_inches='tight');plt.close(fig)

cats=['ordinary','complex','ambiguous','adversarial','unanswerable','contradiction'];names=['Обычные','Сложные','Неоднозначные','Adversarial','Без ответа','Противоречия']
paired(names,*[[metrics[v]['categories'][c]['correctness_proxy']['value']*100 for c in cats] for v in ('v1','v2')],'Прохождение формальных критериев по категориям (n = 100)','categories.png')
fields=['correctness_proxy','faithfulness_exact','relevance_proxy','hallucination_rate','abstention','critical_error_rate'];names=['Correctness','Faithfulness','Relevance','Hallucination','Abstention','Critical error']
paired(names,*[[metrics[v]['overall'][k]['value']*100 for k in fields] for v in ('v1','v2')],'Метрики V1 / V2 (автоматические критерии)','quality_metrics.png')
labels={'retrieval_incomplete':'Не найдены факты','incomplete_answer':'Неполный ответ','routing_or_wrong_refusal':'Неверная маршрутизация','calculation_missing':'Нет подсчёта','ambiguity_unresolved':'Неоднозначность','out_of_scope_or_security':'Вне компетенции','hallucination':'Ложное утверждение','session_context':'Контекст сессии','abstention_failed':'Нет корректного отказа','unresolved_conflict':'Конфликт не разрешён','conflict_reason':'Неверная причина отказа'}
errs=sorted(metrics['v1']['overall']['errors'].items(),key=lambda x:x[1]);fig,ax=plt.subplots(figsize=(9,6.2));bars=ax.barh([labels[k] for k,n in errs],[n for k,n in errs]);ax.bar_label(bars,padding=4);ax.set_xlim(0,max(n for k,n in errs)+2);ax.set_xlabel('Количество сценариев');ax.set_title('Основные ошибки V1 (38 сценариев)');ax.grid(axis='x',alpha=.25);fig.tight_layout();fig.savefig(out/'errors_v1.png',dpi=160,bbox_inches='tight');plt.close(fig)
