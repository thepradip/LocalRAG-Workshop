const $ = id => document.getElementById(id);
let chat = null, busy = false, view = 0;
function node(tag, text, cls) {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (cls) el.className = cls;
  return el;
}
async function api(path, options) {
  const res = await fetch(path, options);
  const value = await res.json();
  if (!res.ok) throw Error(value.error || 'Request failed.');
  return value;
}
const post = body => ({method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
function message(text) { $('status').textContent = text; }
function scrollEnd() { $('thread').scrollTop = $('thread').scrollHeight; }
function renderTurn(t) {
  $('empty').hidden = true;
  const article = node('article');
  article.append(node('p', t.question, 'prompt'), node('p', t.answer, 'answer'));
  for (const s of t.sources) {
    const details = node('details');
    details.append(node('summary', '['+s.number+'] '+s.title+' · '+s.loc),node('small',s.filename),node('blockquote',s.passage));
    article.append(details);
  }
  const votes = node('div');
  for (const [value, icon, label] of [[1,'👍','Thumbs up'],[0,'👎','Thumbs down']]) {
    const button = node('button', icon, 'vote');
    button.setAttribute('aria-label', label);
    button.setAttribute('aria-pressed', String(t.vote === value));
    button.onclick = async () => {
      for (const b of votes.children) b.disabled = true;
      try {
        await api('/api/turns/'+t.id+'/vote',post({value}));
        for (const b of votes.children) b.setAttribute('aria-pressed',String(b === button));
        message('Feedback saved locally.');
      } catch(e) {message(e.message);}
      finally {for (const b of votes.children) b.disabled = false;}
    };
    votes.append(button);
  }
  article.append(votes); $('turns').append(article);
}
async function show(id, fresh = false) {
  if (id && busy) return;
  if (fresh) {
    busy = false;
    $('question').value = '';
    $('ask').querySelector('button').disabled = false;
  }
  const version = ++view;
  try {
    const turns = id ? await api('/api/chats/'+id) : [];
    if (view !== version) return;
    chat = id; localStorage.setItem('folio-chat',id || '');
    $('turns').replaceChildren(); $('empty').hidden = false;
    turns.forEach(renderTurn); document.body.classList.remove('open');
    message(fresh ? 'New chat started.' : '');
    if (fresh) $('question').focus();
    scrollEnd(); await refresh();
  } catch(e) {if (view === version) message(e.message);}
}
async function refresh() {
  const state = await api('/api/state');
  $('books').replaceChildren(...state.books.map(b => node('li', b.filename)));
  $('intro').textContent = state.books.length ? 'Ask a question and follow the citations back to the text.' : 'Choose Add documents to import PDFs, Word files, text, or scans (PNG, JPEG, TIFF).';
  $('history').replaceChildren(...state.chats.map(c => {
    const b = node('button',c.title,'history'+(c.id===chat?' active':''));
    b.onclick = () => show(c.id); return b;
  }));
}
$('menu').onclick = () => document.body.classList.toggle('open');
$('new').onclick = () => show(null, true);
$('add-documents').onclick = () => $('file').click();
$('file').onchange = async event => {
  const files = [...event.target.files]; event.target.disabled = true; $('add-documents').disabled = true;
  const results = [];
  for (const f of files) {
    const data = new FormData(); data.append('file', f); message('Indexing '+f.name+'…');
    try {results.push(f.name+' · '+(await api('/api/books',{method:'POST',body:data})).status);}
    catch(e) {results.push(f.name+' · '+e.message);}
  }
  event.target.value = ''; event.target.disabled = false; $('add-documents').disabled = false;
  message(results.join(' / ')); await refresh();
};
$('ask').onsubmit = async e => {
  e.preventDefault();
  const question = $('question').value.trim();
  if (busy || !question) return;
  const version = ++view; busy = true; $('ask').querySelector('button').disabled = true;
  message('Searching your library and preparing an answer…');
  try {
    const t = await api('/api/ask',post({chat,question}));
    if (view !== version) {
      // The backend saved the answer in its own conversation.
      await refresh();
      if (chat === t.chat && !busy) await show(chat);
      return;
    }
    chat = t.chat; localStorage.setItem('folio-chat',chat); renderTurn(t);
    if ($('question').value.trim() === question) $('question').value='';
    scrollEnd(); message(''); await refresh();
  } catch(e) {if (view === version) message(e.message);}
  finally {
    if (view === version) {
      busy = false;
      $('ask').querySelector('button').disabled = false;
    }
  }
};
$('question').onkeydown = e => {
  if (e.key==='Enter' && !e.shiftKey && !e.isComposing) {e.preventDefault(); $('ask').requestSubmit();}
};
show(localStorage.getItem('folio-chat') || null);
