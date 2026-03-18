import { useState, useRef, useEffect } from "react"
import "./App.css"

function App(){

const [question,setQuestion]=useState("")
const [messages,setMessages]=useState([])
const [role,setRole]=useState("employee")
const [loading,setLoading]=useState(false)

const bottomRef = useRef(null)

useEffect(()=>{

bottomRef.current?.scrollIntoView({behavior:"smooth"})

},[messages])

const newChat=()=>{

setMessages([])

}

const askAI = async () => {

if(question.trim()==="") return

const userMessage={
type:"user",
text:question
}

setMessages(prev=>[...prev,userMessage])

setLoading(true)

let aiIndex

setMessages(prev=>{

aiIndex = prev.length+1

return[

...prev,

{
type:"ai",
text:""
}

]

})

let fullText=""

try{

const response = await fetch(

"http://127.0.0.1:8000/ask",

{
method:"POST",

headers:{
"Content-Type":"application/json"
},

body:JSON.stringify({

question:question,
role:role

})

}

)

if(!response.body){

throw new Error()

}

const reader=response.body.getReader()

const decoder=new TextDecoder()

while(true){

const {value,done}=await reader.read()

if(done) break

const chunk=decoder.decode(value,{stream:true})

fullText+=chunk

setMessages(prev=>{

const copy=[...prev]

copy[copy.length-1]={

type:"ai",
text:fullText

}

return copy

})

}

}catch{

setMessages(prev=>{

const copy=[...prev]

copy[copy.length-1]={

type:"ai",
text:"Backend error"

}

return copy

})

}

setQuestion("")
setLoading(false)

}

return(

<div className="app">

<div className="sidebar">

<h2>PolicyGPT</h2>

<button
className="newChat"
onClick={newChat}
>

+ New Chat

</button>

<select

className="roleSelect"

value={role}

onChange={(e)=>setRole(e.target.value)}

>

<option value="employee">
Employee
</option>

<option value="management">
Management
</option>

</select>

</div>

<div className="chat">

<div className="chatHeader">

Policy AI Assistant

</div>

<div className="messages">

{messages.length===0 && (

<div className="welcome">

<h2>Policy AI Assistant</h2>

<p>Ask any company policy question</p>

</div>

)}

{messages.map((msg,i)=>(

<div
key={i}
className={
msg.type==="user"
?
"userMessage"
:
"aiMessage"
}
>

<div className="bubble">

{msg.text}

</div>

</div>

))}

{loading && (

<div className="aiMessage">

<div className="bubble">

AI typing...

</div>

</div>

)}

<div ref={bottomRef}></div>

</div>

<div className="inputArea">

<input

value={question}

placeholder="Ask a policy question..."

onChange={(e)=>setQuestion(e.target.value)}

onKeyDown={(e)=>{

if(e.key==="Enter"){

askAI()

}

}}

 />

<button onClick={askAI}>

Send

</button>

</div>

</div>

</div>

)

}

export default App