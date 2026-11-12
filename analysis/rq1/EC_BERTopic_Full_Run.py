#!/usr/bin/env python3
"""BERTopic training on 21,499 electronic-ceramics patent texts (RQ1).

Usage:
    pip install bertopic sentence-transformers umap-learn hdbscan safetensors
    python EC_BERTopic_Full_Run.py --input-dir . --output-dir EC_BERTopic_Output

Execution record: this script was run to completion on 7 November 2026 (CPU build,
BERTopic 0.17.4, seed 42). The run wrote BERTopic_Run_Metadata.json ("run_completed": true;
23 topics, 3,897 outliers = 18.13%) together with the topic labels and assignments used in the
paper; these files are included under run_record/. Supplementary Table S3 reproduces the
topic assignments of that run (check_s3_consistency.py verifies this row by row).
"""
import argparse, csv, json, os, platform, random, subprocess, sys, time, zipfile, hashlib
from pathlib import Path
from collections import Counter, defaultdict

CORPUS_FILE = 'EC_BERTopic_Input_21499.csv'
NMF_FILE = 'refit_21499_patent_assignments.csv'
MANIFEST_FILE = 'EC_BERTopic_Corpus_Manifest.json'
MODEL_NAME = 'sentence-transformers/all-MiniLM-L6-v2'
SEED = 42


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, headers, records):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(headers);w.writerows(records)


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def verify(root):
    source=root/CORPUS_FILE
    manifest=json.loads((root/MANIFEST_FILE).read_text(encoding='utf-8'))
    assert digest(source)==manifest['prepared_input_sha256'], 'Corpus SHA256 mismatch.'
    assert manifest['researcher_confirmed_exclusions']==49
    corpus=read_csv(source)
    refs=read_csv(root/NMF_FILE)
    assert len(corpus)==len(refs)==manifest['corpus_rows']==21499
    a=[r['excel_row'] for r in corpus]
    assert len(set(a))==21499
    assert set(a)=={r['excel_row'] for r in refs}
    assert all(len(r['document'])>=100 for r in corpus)
    assert all(2005<=int(r['application_year'])<=2023 for r in corpus)
    print('VERIFIED: 21,499 text records, 49 excluded upstream, IDs aligned with NMF baseline',flush=True)
    print('Country groups:',Counter(r['applicant_country_export'] for r in corpus).most_common(5),flush=True)
    return corpus, refs, manifest


def run(root, out):
    corpus, nmf_refs, manifest=verify(root)
    out.mkdir(parents=True,exist_ok=True)
    import numpy as np
    from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
    from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
    import torch
    from sentence_transformers import SentenceTransformer
    from bertopic import BERTopic
    from bertopic.vectorizers import ClassTfidfTransformer
    from umap import UMAP
    from hdbscan import HDBSCAN

    random.seed(SEED)
    np.random.seed(SEED)
    start=time.time()
    docs=[r['document'] for r in corpus]
    model=SentenceTransformer(MODEL_NAME,device='cuda' if torch.cuda.is_available() else 'cpu')
    print('Embedding device:',model.device,' Model:',MODEL_NAME,flush=True)
    cached=out/'Patent_Embeddings_384d.npy'
    if cached.exists():  # reuse cached embeddings when present
        embeddings=np.load(cached)
    else:
        embeddings=model.encode(docs,batch_size=96 if torch.cuda.is_available() else 32,
                                show_progress_bar=True,normalize_embeddings=True,
                                convert_to_numpy=True)
    assert embeddings.shape==(21499,384),embeddings.shape
    np.save(out/'Patent_Embeddings_384d.npy',embeddings)
    print('Embeddings shape:',embeddings.shape,'elapsed_sec:',round(time.time()-start),flush=True)

    noise_words={
        'invention','present','discloses','disclosed','disclose','provides','provided','provide',
        'relates','relating','related','according','comprises','comprising','comprise',
        'including','includes','include','embodiment','embodiments','method','methods',
        'preparing','preparation','prepared','producing','production','manufacturing',
        'manufacture','using','used','use','thereof','therein','herein','wherein',
        'first','second','third','fourth','plurality','respective','respectively',
        'example','examples','above','following','figure','illustrated','described',
        'formed','forming','formation','improve','improves','improvement','improved',
        'high','low','large','small','good','excellent','obtain','obtained',
        'ceramic','ceramics','electronic','electrical','material','materials',
        'device','devices','solution','effect','advantage','novel',
    }
    umap_model=UMAP(n_neighbors=15,n_components=5,min_dist=0.0,
                    metric='cosine',random_state=SEED,low_memory=True)
    cluster=HDBSCAN(min_cluster_size=120,min_samples=20,metric='euclidean',
                    cluster_selection_method='eom',prediction_data=True)
    vectorizer=CountVectorizer(stop_words=list(set(ENGLISH_STOP_WORDS)|noise_words),
                               ngram_range=(1,2),min_df=10,max_df=0.80,
                               max_features=16000,
                               token_pattern=r'(?u)\b[a-zA-Z][a-zA-Z0-9-]{2,}\b')
    ctfidf=ClassTfidfTransformer(reduce_frequent_words=True)
    topic_model=BERTopic(embedding_model=model,umap_model=umap_model,
        hdbscan_model=cluster,vectorizer_model=vectorizer,ctfidf_model=ctfidf,
        top_n_words=12,calculate_probabilities=False,verbose=True)
    topics,probabilities=topic_model.fit_transform(docs,embeddings=embeddings)
    assert len(topics)==21499
    labels=np.asarray(topics,dtype=np.int32)
    np.save(out/'BERTopic_Topic_Labels.npy',labels)
    prob_arr=np.asarray(probabilities) if probabilities is not None else None
    primary_prob=(prob_arr if prob_arr is not None and prob_arr.ndim==1
                  else (prob_arr.max(axis=1) if prob_arr is not None and prob_arr.ndim==2 else None))

    topic_counts=Counter(map(int,topics))
    summaries=[];topic_terms=[]
    for topic,n in sorted(topic_counts.items(),key=lambda x:(x[0]==-1,-x[1])):
        terms=topic_model.get_topic(int(topic)) if topic!=-1 else []
        terms=terms or []
        summaries.append([topic,n,round(100*n/len(corpus),4),
                          ' / '.join(term for term,_ in terms[:6])])
        for rank,(term,weight) in enumerate(terms,1):
            topic_terms.append([topic,rank,term,float(weight)])
    write_csv(out/'BERTopic_Topic_Summary.csv',
              ['topic_id','patents','share_pct','top6_terms'],summaries)
    write_csv(out/'BERTopic_Topic_Terms.csv',
              ['topic_id','rank','term','cTFIDF_weight'],topic_terms)
    nmf_byid={r['excel_row']:int(r['refit_topic_aligned']) for r in nmf_refs}
    assignments=[];byyear=Counter();by_yt=Counter();bycountry=Counter();by_ct=Counter()
    for i,r in enumerate(corpus):
        t=int(topics[i]);old=nmf_byid[r['excel_row']]
        p=(float(primary_prob[i]) if primary_prob is not None else None)
        assignments.append([r['excel_row'],r['publication_number'],r['application_year'],
                            r['applicant_country_export'],r['primary_ipc'],t,p,old])
        year=int(r['application_year']);country=r['applicant_country_export']
        byyear[year]+=1;by_yt[(year,t)]+=1
        bycountry[country]+=1;by_ct[(country,t)]+=1
    write_csv(out/'BERTopic_Patent_Assignments_21499.csv',
              ['excel_row','publication_number','application_year','applicant_country_export',
               'primary_ipc','bertopic_topic','membership_strength','prior_nmf16_topic'],assignments)
    annual=[];country_rows=[]
    for year in sorted(byyear):
        for topic in sorted(topic_counts):
            n=by_yt[(year,topic)]
            annual.append([year,topic,n,byyear[year],round(n/byyear[year]*100,5)])
    for country,ncountry in bycountry.most_common():
        for topic in sorted(topic_counts):
            n=by_ct[(country,topic)]
            country_rows.append([country,topic,n,ncountry,round(n/ncountry*100,5)])
    write_csv(out/'BERTopic_Yearly_Topic_Shares.csv',
              ['application_year','topic_id','N','annual_total','within_year_pct'],annual)
    write_csv(out/'BERTopic_Country_Topic_Shares.csv',
              ['applicant_country_export','topic_id','N','country_total','within_country_pct'],country_rows)

    compare_labels=np.asarray([nmf_byid[r['excel_row']] for r in corpus],dtype=int)
    active=labels!=-1
    comparison={
       'n_docs':len(corpus),'n_topics_excluding_minus_1':sum(t!=-1 for t in topic_counts),
       'outlier_n':topic_counts.get(-1,0),
       'outlier_pct':round(100*topic_counts.get(-1,0)/len(corpus),4),
       'nmi_against_nmf16_all':float(normalized_mutual_info_score(compare_labels,labels)),
       'ari_against_nmf16_all':float(adjusted_rand_score(compare_labels,labels)),
       'nmi_against_nmf16_nonoutliers':float(normalized_mutual_info_score(compare_labels[active],labels[active])) if active.any() else None,
       'ari_against_nmf16_nonoutliers':float(adjusted_rand_score(compare_labels[active],labels[active])) if active.any() else None,
       'caution':'NMI/ARI compare two unsupervised partitions, not topic accuracy. -1 is an outlier topic, not a patent exclusion.'
    }
    (out/'NMF_BERTopic_Partition_Comparison.json').write_text(json.dumps(comparison,ensure_ascii=False,indent=2),encoding='utf-8')

    # Human-readable representative records: higher membership strength first, distinct displayed abstracts.
    examples=[];seen=defaultdict(set)
    topic_order=sorted([t for t in topic_counts if t!=-1],key=lambda t:-topic_counts[t])
    for t in topic_order:
        idxs=[i for i,x in enumerate(topics) if int(x)==t]
        idxs.sort(key=lambda i:float(primary_prob[i]) if primary_prob is not None else 0,reverse=True)
        for i in idxs:
            doc_key=docs[i][:300].lower()
            if doc_key in seen[t]:continue
            seen[t].add(doc_key)
            r=corpus[i]
            examples.append([t,r['publication_number'],r['application_year'],r['primary_ipc'],
                             r['document'][:350],float(primary_prob[i]) if primary_prob is not None else None])
            if len(seen[t])>=6:break
    write_csv(out/'BERTopic_Representative_Documents.csv',
              ['topic_id','publication_number','application_year','primary_ipc',
               'document_excerpt','membership_strength'],examples)

    # Save safe topic representation. Does not include raw embeddings, so keep the outputs above.
    try:
        topic_model.save(str(out/'BERTopic_Model_safetensors'),serialization='safetensors',
                         save_ctfidf=True,save_embedding_model=MODEL_NAME)
        print('Saved model representation',flush=True)
    except Exception as exc:
        (out/'MODEL_SAVE_WARNING.txt').write_text(repr(exc),encoding='utf-8')
        print('Model serialization warning',repr(exc),flush=True)

    # Publication-ready draft figures (interpretation awaits manual label review).
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sorted_topic=[(t,n) for t,n in topic_counts.most_common() if t!=-1][:20]
    if sorted_topic:
        fig,ax=plt.subplots(figsize=(10,6))
        ax.barh([str(t) for t,n in sorted_topic][::-1],[n for t,n in sorted_topic][::-1])
        ax.set_title('BERTopic: 20 largest non-outlier topics (provisional)')
        ax.set_xlabel('Patent records');ax.set_ylabel('Topic ID')
        fig.tight_layout();fig.savefig(out/'BERTopic_Topic_Counts.png',dpi=170);plt.close(fig)
    years=sorted(byyear)
    frequent=[t for t,n in topic_counts.most_common() if t!=-1][:8]
    if frequent:
        fig,ax=plt.subplots(figsize=(11,5))
        for t in frequent:
            ax.plot(years,[by_yt[(y,t)]/byyear[y]*100 for y in years],label=f'Topic {t}')
        ax.set_title('Annual BERTopic shares: eight most common non-outlier topics')
        ax.set_xlabel('Application year');ax.set_ylabel('Within-year share (%)')
        ax.legend(ncol=4,fontsize=8)
        fig.tight_layout();fig.savefig(out/'BERTopic_Annual_Trajectories.png',dpi=170);plt.close(fig)

    versions={}
    try:
        import importlib.metadata as im
        for pkg in ['bertopic','sentence-transformers','umap-learn','hdbscan','scikit-learn','numpy','torch']:
            versions[pkg]=im.version(pkg)
    except Exception:pass
    (out/'BERTopic_Run_Metadata.json').write_text(json.dumps({
        'method':'ACTUAL BERTopic (sentence-transformers + UMAP + HDBSCAN + c-TF-IDF)',
        'run_completed':True,'embedding_model':MODEL_NAME,
        'umap':{'n_neighbors':15,'n_components':5,'min_dist':0,'metric':'cosine','random_state':42},
        'hdbscan':{'min_cluster_size':120,'min_samples':20,'metric':'euclidean','method':'eom'},
        'seed':42,'corpus_manifest':manifest,'comparison':comparison,'versions':versions,
        'runtime_seconds':round(time.time()-start,1),
        'research_caveat':'Author-confirmed 49 excluded before fitting. BERTopic -1 outliers retained as uncertain topic assignments; NOT removed as irrelevant patents. Label verification pending.'
    },ensure_ascii=False,indent=2),encoding='utf-8')
    print('BERTopic COMPLETE. Summary:',comparison,flush=True)
    package=out.parent/'EC_BERTopic_Actual_Results.zip'
    with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(out.parent))
    assert zipfile.ZipFile(package).testzip() is None
    print('RESULT_PACKAGE',package,package.stat().st_size,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input-dir',default='.')
    parser.add_argument('--output-dir',default='EC_BERTopic_Output')
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    src=Path(args.input_dir);out=Path(args.output_dir)
    verify(src)
    if args.verify_only:
        print('VERIFY-ONLY PASS. Actual BERTopic training NOT executed.',flush=True)
        return
    run(src,out)

if __name__=='__main__':main()
