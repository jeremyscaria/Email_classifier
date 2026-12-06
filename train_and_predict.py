"""Train, evaluate and predict for the spam/ham email classifier.
Provide the combined labelled CSV as the first command-line argument.
The script trains the models, saves model_bundle.pkl, evaluates the
held-out split, and predicts emails in the test/ directory if present.
"""
import re
import unicodedata
from collections import Counter
import numpy as np
from scipy.sparse import csr_matrix
from nltk.stem import PorterStemmer

STOPWORDS=set('a about above after again against all am an and any are as at be because been before being below between both but by can could did do does doing down during each few for from further had has have having he her here hers herself him himself his how i if in into is it its itself just me more most my myself no nor not of off on once only or other our ours ourselves out over own same she should so some such than that the their theirs them themselves then there these they this those through to too under until up very was we were what when where which while who whom why will with would you your yours yourself yourselves'.split())
CONTRACTIONS={"can't":"can not","cannot":"can not","won't":"will not","n't":" not","'re":" are","'ve":" have","'ll":" will","'d":" would","'m":" am","it's":"it is","that's":"that is","what's":"what is","i'm":"i am","we're":"we are","they're":"they are","you're":"you are"}
STEMMER=PorterStemmer()

def normalize_email(text):
    text=str(text or '').lower()
    text=unicodedata.normalize('NFKD',text).encode('ascii','ignore').decode('ascii')
    text=re.sub(r'https?://\S+|www\.\S+',' urltoken ',text)
    text=re.sub(r'\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b',' emailtoken ',text)
    text=re.sub(r'[$£€₹]',' currencytoken ',text)
    text=re.sub(r"\bcan't\b|\bcannot\b|\bwon't\b|n't|'re|'ve|'ll|'d|'m",lambda m:CONTRACTIONS.get(m.group(0),m.group(0)),text)
    text=re.sub(r'\d+(?:[.,]\d+)*',' numbertoken ',text)
    text=re.sub(r'(.)\1{2,}',r'\1\1',text)
    text=re.sub(r'[^a-z\s]',' ',text)
    tokens=[]
    for word in text.split():
        if len(word)<2 or word in STOPWORDS:continue
        if word in {'subject','enron'}:continue
        tokens.append(STEMMER.stem(word))
    return tokens

def make_terms(text,use_bigrams=True):
    words=normalize_email(text)
    if not use_bigrams:return words
    return words+['__'.join((words[i],words[i+1])) for i in range(len(words)-1)]

class EmailVectorizer:
    def __init__(self,min_df=2,max_features=12000,use_bigrams=True):
        self.min_df=min_df
        self.max_features=max_features
        self.use_bigrams=use_bigrams
        self.vocabulary_={}
        self.idf_=None
    def fit(self,texts):
        doc_freq=Counter()
        term_freq=Counter()
        docs=[make_terms(t,self.use_bigrams) for t in texts]
        for terms in docs:
            term_freq.update(terms)
            doc_freq.update(set(terms))
        candidates=[(term,count) for term,count in doc_freq.items() if count>=self.min_df]
        candidates.sort(key=lambda z:(-term_freq[z[0]],z[0]))
        candidates=candidates[:self.max_features]
        self.vocabulary_={term:i for i,(term,_) in enumerate(candidates)}
        n=max(len(docs),1)
        self.idf_=np.ones(len(self.vocabulary_),dtype=float)
        for term,j in self.vocabulary_.items():self.idf_[j]=np.log((1+n)/(1+doc_freq[term]))+1
        self.n_features_=len(self.vocabulary_)
        return self
    def transform_counts(self,texts):
        rows=[];cols=[];data=[]
        for i,text in enumerate(texts):
            counts=Counter(make_terms(text,self.use_bigrams))
            for term,count in counts.items():
                j=self.vocabulary_.get(term)
                if j is not None:rows.append(i);cols.append(j);data.append(count)
        return csr_matrix((np.asarray(data,dtype=float),(rows,cols)),shape=(len(texts),self.n_features_))
    def transform_tfidf(self,texts):
        x=self.transform_counts(texts)
        if x.nnz==0:return x
        x.data=np.log1p(x.data)
        x=x.multiply(self.idf_).tocsr()
        norms=np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
        norms[norms==0]=1
        x= x.multiply((1/norms)[:,None]).tocsr()
        return x
    def fit_transform(self,texts):
        self.fit(texts)
        return self.transform_counts(texts),self.transform_tfidf(texts)
    def transform(self,texts,mode='tfidf'):
        return self.transform_counts(texts) if mode=='count' else self.transform_tfidf(texts)

import numpy as np
from scipy.special import expit
from sklearn.svm import SVC

class MultinomialNB:
    def __init__(self,alpha=1.0):self.alpha=alpha
    def fit(self,x,y):
        y=np.asarray(y,dtype=int);n_features=x.shape[1]
        self.classes_=np.array([0,1])
        self.class_log_prior_=np.log(np.bincount(y,minlength=2)/len(y))
        self.feature_log_prob_=np.zeros((2,n_features))
        for c in self.classes_:
            totals=np.asarray(x[y==c].sum(axis=0)).ravel()
            self.feature_log_prob_[c]=np.log((totals+self.alpha)/(totals.sum()+self.alpha*n_features))
        return self
    def decision_function(self,x):
        scores=np.asarray(x@self.feature_log_prob_.T)+self.class_log_prior_
        return scores[:,1]-scores[:,0]
    def predict(self,x):return (self.decision_function(x)>=0).astype(int)

class LogisticRegressionScratch:
    def __init__(self,reg=0.01,learning_rate=1.0,max_iter=500):
        self.reg=reg;self.learning_rate=learning_rate;self.max_iter=max_iter
    def fit(self,x,y):
        y=np.asarray(y,dtype=float);n,d=x.shape
        self.coef_=np.zeros(d);self.intercept_=0.0
        for _ in range(self.max_iter):
            p=expit(np.asarray(x@self.coef_).ravel()+self.intercept_)
            error=p-y
            grad_w=np.asarray(x.T@error).ravel()/n+self.reg*self.coef_
            grad_b=float(error.mean())
            self.coef_-=self.learning_rate*grad_w
            self.intercept_-=self.learning_rate*grad_b
        return self
    def decision_function(self,x):return np.asarray(x@self.coef_).ravel()+self.intercept_
    def predict_proba(self,x):return expit(self.decision_function(x))
    def predict(self,x):return (self.decision_function(x)>=0).astype(int)

def make_model(name,param):
    if name=='Multinomial NB':return MultinomialNB(alpha=float(param))
    if name=='Logistic Regression':return LogisticRegressionScratch(reg=float(param))
    if name=='SVM Linear':return SVC(C=float(param),kernel='linear')
    if name=='SVM RBF':return SVC(C=float(param),kernel='rbf',gamma='scale')
    raise ValueError('Unknown model: '+name)

import os,json,csv,pickle,argparse
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT=os.path.dirname(os.path.abspath(__file__))
DATA=os.path.join(ROOT,'combined_email_dataset.csv')
PLOT=os.path.join(ROOT,'plots')
OUT=os.path.join(ROOT,'results')
os.makedirs(PLOT,exist_ok=True);os.makedirs(OUT,exist_ok=True)
RNG=225
C_GRID=np.round(np.linspace(1,15,10),2).tolist()

def load_data(path=DATA):
    if not os.path.exists(path):raise FileNotFoundError("Run clean_dataset.py first to create combined_email_dataset.csv.")
    df=pd.read_csv(path,encoding='utf-8',encoding_errors='replace')
    lookup={c.lower().strip():c for c in df.columns}
    body_col=lookup.get('body') or lookup.get('text') or lookup.get('message')
    label_col=lookup.get('label') or lookup.get('spam/ham') or lookup.get('spam')
    if body_col is None or label_col is None:raise ValueError('CSV must contain Body and Label columns.')
    source_col=lookup.get('source')
    cols=[body_col,label_col]+([source_col] if source_col else [])
    df=df[cols].copy();df.columns=['Body','Label']+(['Source'] if source_col else [])
    df['Body']=df['Body'].fillna('').astype(str)
    def label_value(v):
        s=str(v).strip().lower()
        if s in {'1','spam','true','yes'}:return 1
        if s in {'0','ham','non-spam','nonspam','false','no'}:return 0
        try:
            z=int(float(s))
            if z in (0,1):return z
        except Exception:pass
        return np.nan
    df['Label']=df['Label'].map(label_value)
    df=df.dropna(subset=['Label']);df['Label']=df['Label'].astype(int)
    df=df[df['Body'].str.strip().ne('')].drop_duplicates(subset=['Body','Label']).reset_index(drop=True)
    if set(df['Label'].unique())!={0,1}:raise ValueError('Both labels 0 (ham) and 1 (spam) must occur.')
    return df

def stratified_split(y,seed=RNG):
    rng=np.random.default_rng(seed);parts={'train':[],'val':[],'test':[]}
    for c in (0,1):
        ix=np.where(np.asarray(y)==c)[0];rng.shuffle(ix)
        n_test=int(round(0.20*len(ix)));n_val=int(round(0.125*(len(ix)-n_test)))
        parts['test'].extend(ix[:n_test]);parts['val'].extend(ix[n_test:n_test+n_val]);parts['train'].extend(ix[n_test+n_val:])
    for k in parts:rng.shuffle(parts[k]);parts[k]=np.asarray(parts[k],dtype=int)
    return parts

def metrics(y_true,y_pred,scores):
    y_true=np.asarray(y_true,dtype=int);y_pred=np.asarray(y_pred,dtype=int)
    tp=int(np.sum((y_true==1)&(y_pred==1)));tn=int(np.sum((y_true==0)&(y_pred==0)))
    fp=int(np.sum((y_true==0)&(y_pred==1)));fn=int(np.sum((y_true==1)&(y_pred==0)))
    acc=(tp+tn)/max(len(y_true),1);prec=tp/max(tp+fp,1);rec=tp/max(tp+fn,1);f1=2*prec*rec/max(prec+rec,1e-15)
    order=np.argsort(np.asarray(scores));ranks=np.empty(len(order),dtype=float);ranks[order]=np.arange(1,len(order)+1)
    # Average ranks handle tied decision scores.
    vals=np.asarray(scores);unique,inverse,counts=np.unique(vals,return_inverse=True,return_counts=True)
    start=1;avg=np.zeros(len(unique))
    for i,n in enumerate(counts):avg[i]=(start+start+n-1)/2;start+=n
    ranks=avg[inverse];npos=int(np.sum(y_true==1));nneg=len(y_true)-npos
    auc_value=(ranks[y_true==1].sum()-npos*(npos+1)/2)/(npos*nneg) if npos and nneg else float('nan')
    return {'accuracy':acc,'precision':prec,'recall':rec,'f1':f1,'roc_auc':float(auc_value),'tn':tn,'fp':fp,'fn':fn,'tp':tp}

def model_score(model,x):
    if hasattr(model,'decision_function'):return np.asarray(model.decision_function(x)).ravel()
    return np.asarray(model.predict(x)).ravel()

def top_words(texts,labels,label,n=20):
    counts=Counter()
    for text,y in zip(texts,labels):
        if int(y)==label:counts.update(set(normalize_email(text)))
    return counts.most_common(n)

def make_eda(df,train_idx):
    tr=df.iloc[train_idx];counts=tr['Label'].value_counts().reindex([0,1],fill_value=0)
    plt.figure(figsize=(6,4));plt.bar(['Ham','Spam'],counts.values);plt.xlabel('Email class');plt.ylabel('Number of emails');plt.title('Class distribution in training data');plt.tight_layout();plt.savefig(os.path.join(PLOT,'01_class_distribution.png'),dpi=180);plt.close()
    lengths=tr['Body'].map(lambda x:len(str(x).split()))
    plt.figure(figsize=(7,4.5));plt.hist(lengths[tr['Label']==0],bins=40,alpha=.65,label='Ham');plt.hist(lengths[tr['Label']==1],bins=40,alpha=.65,label='Spam');plt.xlabel('Number of whitespace-separated words');plt.ylabel('Number of emails');plt.title('Email length distribution');plt.legend();plt.tight_layout();plt.savefig(os.path.join(PLOT,'02_email_length_distribution.png'),dpi=180);plt.close()
    for label,name,num in [(1,'spam',3),(0,'ham',4)]:
        words=top_words(tr['Body'].tolist(),tr['Label'].tolist(),label,20);terms=[x[0] for x in words][::-1];freq=[x[1] for x in words][::-1]
        plt.figure(figsize=(7,5));plt.barh(terms,freq);plt.xlabel('Number of training emails containing the word');plt.ylabel('Token');plt.title('Most frequent tokens in '+name+' emails');plt.tight_layout();plt.savefig(os.path.join(PLOT,f'0{num}_{name}_top_words.png'),dpi=180);plt.close()
        try:
            from wordcloud import WordCloud
            corpus=' '.join(' '.join(normalize_email(t)) for t,y in zip(tr['Body'],tr['Label']) if int(y)==label)
            cloud=WordCloud(width=1000,height=500,background_color='white',collocations=False,random_state=42).generate(corpus)
            plt.figure(figsize=(10,5));plt.imshow(cloud);plt.axis('off');plt.title(name.title()+' word cloud');plt.tight_layout();plt.savefig(os.path.join(PLOT,f'0{num+2}_{name}_wordcloud.png'),dpi=180);plt.close()
        except ImportError:pass

def choose(candidates,xtr,ytr,xval,yval):
    best=None;records=[]
    for name,param in candidates:
        model=make_model(name,param);model.fit(xtr,ytr);pred=model.predict(xval);score=model_score(model,xval);m=metrics(yval,pred,score)
        record={'model':name,'parameter':param,**m};records.append(record)
        rank=(m['accuracy'],m['f1'])
        if best is None or rank>best['rank']:best={'name':name,'param':param,'rank':rank,'validation':m}
    return best,records

def plot_svm_tuning(records):
    plt.figure(figsize=(7,4.5))
    for name in ('SVM Linear','SVM RBF'):
        data=[r for r in records if r['model']==name]
        if data:plt.plot([r['parameter'] for r in data],[r['accuracy'] for r in data],marker='o',label=name.replace('SVM ','') )
    plt.xlabel('Regularisation parameter C');plt.ylabel('Validation accuracy');plt.title('SVM kernel and regularisation comparison');plt.grid(True,alpha=.3);plt.legend();plt.tight_layout();plt.savefig(os.path.join(PLOT,'07_svm_kernel_tuning.png'),dpi=180);plt.close()

def write_macros(df,split,feature_count,selected,all_results):
    def pct(v):return f'{v:.4f}'
    lines=[]
    def cmd(k,v):lines.append('\\renewcommand{\\'+k+'}{'+str(v)+'}')
    cmd('DataCount',len(df));cmd('HamCount',int((df.Label==0).sum()));cmd('SpamCount',int((df.Label==1).sum()))
    for k,idx in split.items():cmd(k.title()+'Count',len(idx));cmd(k.title()+'Ham',int((df.iloc[idx].Label==0).sum()));cmd(k.title()+'Spam',int((df.iloc[idx].Label==1).sum()))
    cmd('FeatureCount',feature_count);cmd('BestModel',selected['name']);cmd('BestParameter',selected['param'])
    manifest_path=os.path.join(ROOT,'dataset_manifest.json')
    if os.path.exists(manifest_path):
        with open(manifest_path,encoding='utf-8') as manifest_file:manifest=json.load(manifest_file)
        cmd('CourseRows',manifest.get('primary_selected',0));cmd('SupplementRows',manifest.get('supplement_selected',0));cmd('SupplementDuplicates',manifest.get('exact_duplicates_removed_from_supplement',0))
    cmd('BestValidationAccuracy',pct(selected['validation']['accuracy']));cmd('BestTestAccuracy',pct(selected['test']['accuracy']))
    cmd('BestTestPrecision',pct(selected['test']['precision']));cmd('BestTestRecall',pct(selected['test']['recall']));cmd('BestTestFone',pct(selected['test']['f1']));cmd('BestTestAUC',pct(selected['test']['roc_auc']))
    for k in ('tn','fp','fn','tp'):cmd('Best'+k.upper(),selected['test'][k])
    slugs={'Multinomial NB':'MNB','Logistic Regression':'LR','SVM Linear':'SVMLinear','SVM RBF':'SVMRBF'}
    for row in all_results:
        slug=slugs[row['model']]
        cmd(slug+'ValAcc',pct(row['validation_accuracy']));cmd(slug+'TestAcc',pct(row['test_accuracy']))
        cmd(slug+'Precision',pct(row['test_precision']));cmd(slug+'Recall',pct(row['test_recall']))
        cmd(slug+'Fone',pct(row['test_f1']));cmd(slug+'AUC',pct(row['test_roc_auc']));cmd(slug+'Param',row['parameter'])
    os.makedirs(os.path.join(OUT,'latex'),exist_ok=True)
    with open(os.path.join(OUT,'latex','report_values.tex'),'w') as f:f.write('\n'.join(lines)+'\n')

def roc_points(y_true,scores):
    y_true=np.asarray(y_true,dtype=int);scores=np.asarray(scores,dtype=float)
    order=np.argsort(-scores);ys=y_true[order];ss=scores[order]
    positives=max(int((y_true==1).sum()),1);negatives=max(int((y_true==0).sum()),1)
    tp=0;fp=0;fpr=[0.0];tpr=[0.0];i=0
    while i<len(order):
        threshold=ss[i]
        while i<len(order) and ss[i]==threshold:
            if ys[i]==1:tp+=1
            else:fp+=1
            i+=1
        tpr.append(tp/positives);fpr.append(fp/negatives)
    return np.asarray(fpr),np.asarray(tpr)

def write_test_package(test_text,ytest,sources=None):
    import zipfile,shutil
    package=os.path.join(OUT,'heldout_test_emails');test_dir=os.path.join(package,'test')
    if os.path.isdir(package):shutil.rmtree(package)
    os.makedirs(test_dir,exist_ok=True);labels=[]
    for i,(text,label) in enumerate(zip(test_text,ytest)):
        filename='email.txt' if i==0 else f'email{i}.txt'
        with open(os.path.join(test_dir,filename),'w',encoding='utf-8',errors='replace') as f:f.write(str(text))
        labels.append({'filename':filename,'actual_label':int(label)})
    pd.DataFrame(labels).to_csv(os.path.join(package,'test_labels.csv'),index=False)
    with zipfile.ZipFile(os.path.join(OUT,'heldout_test_emails.zip'),'w',zipfile.ZIP_DEFLATED) as archive:
        for name in os.listdir(test_dir):archive.write(os.path.join(test_dir,name),arcname='test/'+name)
        archive.write(os.path.join(package,'test_labels.csv'),arcname='test_labels.csv')

def main(data_path=None):
    df=load_data(data_path or DATA);y=df['Label'].to_numpy();texts=df['Body'].tolist();split=stratified_split(y)
    make_eda(df,split['train'])
    train_text=[texts[i] for i in split['train']];val_text=[texts[i] for i in split['val']];test_text=[texts[i] for i in split['test']]
    vectorizer=EmailVectorizer(min_df=2,max_features=12000,use_bigrams=True);count_all,tfidf_all=vectorizer.fit_transform(train_text)
    ytr=y[split['train']];yval=y[split['val']];ytest=y[split['test']]
    # Fit vocabulary on the training portion only; validation and test never affect feature selection.
    count_val=vectorizer.transform_counts(val_text);tfidf_val=vectorizer.transform_tfidf(val_text)
    candidates=[]
    for a in (0.1,0.5,1.0,2.0,5.0):candidates.append(('Multinomial NB',a))
    for reg in (0.0001,0.001,0.01,0.1):candidates.append(('Logistic Regression',reg))
    for kernel in ('SVM Linear','SVM RBF'):
        for c in C_GRID:candidates.append((kernel,c))
    records=[];best_by_model=[]
    for name in ('Multinomial NB','Logistic Regression','SVM Linear','SVM RBF'):
        subset=[x for x in candidates if x[0]==name]
        if name=='Multinomial NB':xtr=count_all;xv=count_val
        else:xtr=tfidf_all;xv=tfidf_val
        best,rec=choose(subset,xtr,ytr,xv,yval);records.extend(rec);best_by_model.append(best)
    plot_svm_tuning(records)
    best_global=max(best_by_model,key=lambda b:(b['rank'][0],b['rank'][1]))
    # Refit each selected configuration on train+validation, then evaluate the held-out test set once.
    fit_idx=np.concatenate([split['train'],split['val']]);fit_text=[texts[i] for i in fit_idx];yfit=y[fit_idx]
    final_rows=[];final_models={};roc_data={}
    for best in best_by_model:
        vec=EmailVectorizer(min_df=2,max_features=12000,use_bigrams=True);cnt,tf=vec.fit_transform(fit_text)
        if best['name']=='Multinomial NB':xfit=cnt;xte=vec.transform_counts(test_text)
        else:xfit=tf;xte=vec.transform_tfidf(test_text)
        model=make_model(best['name'],best['param']);model.fit(xfit,yfit)
        pred=model.predict(xte);score=model_score(model,xte);m=metrics(ytest,pred,score)
        row={'model':best['name'],'parameter':best['param'],'validation_accuracy':best['validation']['accuracy'],**{'test_'+k:v for k,v in m.items()}}
        final_rows.append(row);final_models[best['name']]={'model':model,'vectorizer':vec,'mode':'count' if best['name']=='Multinomial NB' else 'tfidf','validation':best['validation'],'test':m,'parameter':best['param']}
        roc_data[best['name']]=(pred,score)
    selected=next(r for r in final_rows if r['model']==best_global['name'])
    selected_model=final_models[best_global['name']]
    # Plots of final held-out results.
    names=[r['model'] for r in final_rows];acc=[r['test_accuracy'] for r in final_rows];f1=[r['test_f1'] for r in final_rows]
    x=np.arange(len(names));w=.36
    plt.figure(figsize=(9,4.8));plt.bar(x-w/2,acc,w,label='Accuracy');plt.bar(x+w/2,f1,w,label='F1-score');plt.xticks(x,names,rotation=15);plt.ylim(0,1.02);plt.xlabel('Classifier');plt.ylabel('Test score');plt.title('Classifier comparison on held-out test data');plt.legend();plt.tight_layout();plt.savefig(os.path.join(PLOT,'08_model_comparison.png'),dpi=180);plt.close()
    ypred=selected_model['model'].predict(selected_model['vectorizer'].transform(test_text,selected_model['mode']))
    tn=selected['test_tn'];fp=selected['test_fp'];fn=selected['test_fn'];tp=selected['test_tp']
    plt.figure(figsize=(5,4.5));plt.imshow([[tn,fp],[fn,tp]],cmap='Blues');plt.xticks([0,1],['Ham','Spam']);plt.yticks([0,1],['Ham','Spam']);plt.xlabel('Predicted label');plt.ylabel('Actual label');plt.title('Confusion matrix: '+best_global['name'])
    for i in range(2):
        for j in range(2):plt.text(j,i,str([[tn,fp],[fn,tp]][i][j]),ha='center',va='center')
    plt.tight_layout();plt.savefig(os.path.join(PLOT,'09_confusion_matrix.png'),dpi=180);plt.close()
    plt.figure(figsize=(6.5,5))
    for name,(pred_i,score_i) in roc_data.items():
        fpr,tpr=roc_points(ytest,score_i);plt.plot(fpr,tpr,label=name+' (AUC='+format(metrics(ytest,pred_i,score_i)['roc_auc'],'.3f')+')')
    plt.plot([0,1],[0,1],linestyle='--',label='Chance');plt.xlabel('False positive rate');plt.ylabel('True positive rate');plt.title('ROC curves on held-out test data');plt.legend();plt.grid(True,alpha=.25);plt.tight_layout();plt.savefig(os.path.join(PLOT,'10_roc_curves.png'),dpi=180);plt.close()
    # Full parameter sweep table and test metrics.
    pd.DataFrame(records).to_csv(os.path.join(OUT,'validation_tuning.csv'),index=False)
    pd.DataFrame(final_rows).to_csv(os.path.join(OUT,'test_model_comparison.csv'),index=False)
    details={'dataset_rows':len(df),'ham':int((y==0).sum()),'spam':int((y==1).sum()),'split':{k:len(v) for k,v in split.items()},'features':vectorizer.n_features_,'selected_model':best_global['name'],'selected_parameter':best_global['param'],'selected_validation':best_global['validation'],'selected_test':selected_model['test'],'all_models':final_rows}
    with open(os.path.join(OUT,'results.json'),'w') as f:json.dump(details,f,indent=2)
    with open(os.path.join(ROOT,'model_bundle.pkl'),'wb') as f:pickle.dump({'model':selected_model['model'],'vectorizer':selected_model['vectorizer'],'mode':selected_model['mode'],'name':best_global['name'],'parameter':best_global['param']},f)
    test_frame={'Body':test_text,'Label':ytest}
    if 'Source' in df.columns:test_frame['Source']=df.iloc[split['test']]['Source'].to_numpy()
    pd.DataFrame(test_frame).to_csv(os.path.join(OUT,'heldout_test_dataset.csv'),index=False)
    write_test_package(test_text,ytest)
    pd.DataFrame({'filename':[f'test_row_{i}.txt' for i in range(len(ytest))],'actual_label':ytest,'predicted_label':ypred}).to_csv(os.path.join(OUT,'heldout_test_predictions.csv'),index=False)
    write_macros(df,split,vectorizer.n_features_, {'name':best_global['name'],'param':best_global['param'],'validation':best_global['validation'],'test':selected_model['test']},final_rows)
    print('Dataset rows:',len(df),'Ham:',int((y==0).sum()),'Spam:',int((y==1).sum()))
    print('Split:',{k:len(v) for k,v in split.items()})
    print('Features:',vectorizer.n_features_)
    print('Selected:',best_global['name'],'parameter:',best_global['param'])
    print('Validation accuracy:',round(best_global['validation']['accuracy'],5))
    print('Test metrics:',selected_model['test'])
    print('Held-out test email package: results/heldout_test_emails.zip')
    print('Files saved in plots/, results/ and model_bundle.pkl')




def email_number(name):
    match=re.fullmatch(r'email(\d*)\.txt',name,re.IGNORECASE)
    if not match:return None
    return int(match.group(1)) if match.group(1) else 0

def classify_test_folder(folder=None,bundle_path=None):
    if folder is None: folder=os.path.join(ROOT,'test')
    if bundle_path is None: bundle_path=os.path.join(ROOT,'model_bundle.pkl')
    if not os.path.exists(bundle_path):
        raise FileNotFoundError('Trained model_bundle.pkl not found. Run this script first.')
    if not os.path.isdir(folder):
        print('No test folder found; training and evaluation are complete.')
        return []
    with open(bundle_path,'rb') as f: bundle=pickle.load(f)
    files=[os.path.join(folder,n) for n in os.listdir(folder)
           if email_number(n) is not None and os.path.isfile(os.path.join(folder,n))]
    files.sort(key=lambda p:email_number(os.path.basename(p)))
    if not files:
        print('No email.txt, email1.txt, email2.txt, ... files found in test/.')
        return []
    texts=[]
    for path in files:
        with open(path,'r',encoding='utf-8',errors='replace') as f: texts.append(f.read())
    x=bundle['vectorizer'].transform(texts,bundle['mode'])
    predictions=bundle['model'].predict(x)
    rows=[]
    for path,label in zip(files,predictions):
        value='+1' if int(label)==1 else '0'
        rows.append((os.path.basename(path),value))
        print(os.path.basename(path),value)
    with open(os.path.join(ROOT,'predictions.csv'),'w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['filename','prediction']);writer.writerows(rows)
    print('Saved predictions.csv')
    return rows

if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Train spam/ham classifier and predict emails.')
    parser.add_argument('csv_path',nargs='?',default=DATA,help='Path to combined labelled CSV (default: combined_email_dataset.csv beside this script).')
    parser.add_argument('--test-dir',default=os.path.join(ROOT,'test'),help='Folder containing email.txt, email1.txt, ...')
    args=parser.parse_args()
    main(args.csv_path)
    classify_test_folder(folder=args.test_dir)
