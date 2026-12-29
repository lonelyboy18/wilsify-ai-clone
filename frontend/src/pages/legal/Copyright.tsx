import { LegalPage, ToFill } from "./LegalPage";

export function Copyright() {
  return (
    <LegalPage title="Copyright complaints">
      <p>Use this page if you own a song, lyrics or sheet music (or act for the owner) and think that Wilsify holds or shows it without permission.</p>
      <section>
        <h2>Where to write</h2>
        <p>
          Email: <ToFill>complaint email, to be set up before launch</ToFill>
          <br />
          Grievance officer: <ToFill>name, phone and postal address</ToFill>
        </p>
      </section>
      <section>
        <h2>What to send</h2>
        <ul>
          <li>Your name, address, phone number and email, and whom you act for.</li>
          <li>The work: title, artist or author, and something that shows you own it or may act for the owner.</li>
          <li>Where it is on Wilsify: a link, or the user and song name, with a screenshot if you have one.</li>
          <li>Why the use is not allowed.</li>
          <li>A statement that the details are true, and your signature (typing your full name is enough by email).</li>
          <li><ToFill>lawyer to check this list against Rule 75 of the Copyright Rules, 2013, including the promise to file a court case</ToFill></li>
        </ul>
      </section>
      <section>
        <h2>What we do</h2>
        <ul>
          <li>We confirm that we got your complaint and read it.</li>
          <li>If it is complete, we remove or block the material while we look into it.</li>
          <li>We tell the user, who can answer if they think it is a mistake.</li>
          <li><ToFill>lawyer to set the time limits for each step under the Copyright Rules, 2013 and the IT Rules, 2021</ToFill></li>
        </ul>
        <p className="mt-2">Uploaded songs are private to one user and are deleted automatically within hours, so a file may already be gone when we read your complaint.</p>
      </section>
      <section>
        <h2>If your upload was removed by mistake</h2>
        <p>Write to the same address. Say what was removed and why you have the right to use it.</p>
      </section>
      <section>
        <h2>False complaints</h2>
        <p>Please complain only if you are sure. Knowingly false complaints can have legal consequences. <ToFill>lawyer to confirm the wording</ToFill></p>
      </section>
    </LegalPage>
  );
}
