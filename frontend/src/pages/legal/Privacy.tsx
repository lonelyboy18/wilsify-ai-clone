import { Link } from "react-router-dom";
import { usePublicConfig } from "../../lib/publicMode";
import { LegalPage, ToFill } from "./LegalPage";

/**
 * Written from what the code stores and sends in public mode (checked 28 Dec 2026). Change it together with the code:
 * lib/cloudSync, lib/settings, lib/mediaStore, lib/guitar/notes, and in the backend private_media, ai_tutor and main's request log.
 */
export function Privacy() {
  const { keepHours, maxHours, termsVersion } = usePublicConfig();
  return (
    <LegalPage title="Privacy policy">
      <p>
        Version: {termsVersion || "draft"}. Wilsify is operated by <ToFill>legal name and address of the operator</ToFill>. This page says what we store, where it goes and how you delete it.
      </p>
      <section>
        <h2>1. In short</h2>
        <ul>
          <li>Songs you upload are private to you and leave our server after a few hours.</li>
          <li>We don't sell your data, show ads or use analytics or advertising trackers.</li>
          <li>We don't use your songs to train AI models.</li>
          <li>Questions you ask the AI tutor go to Google, together with some facts about the open song. Your audio does not.</li>
        </ul>
      </section>
      <section>
        <h2>2. Your account</h2>
        <p>
          We store your email address, your first and last name, and when you signed up and signed in. Your password is stored only as a scrambled hash. If you continue with Google, Google gives us your name, email address and
          profile picture. Accounts are kept for us by Supabase, on servers in <ToFill>region of the Supabase project</ToFill>.
        </p>
      </section>
      <section>
        <h2>3. Songs and sheet photos you upload</h2>
        <ul>
          <li>The file, and everything made from it on our server, can be opened only by you.</li>
          <li>It is deleted {keepHours} hours after you last use it, and at most {maxHours} hours after the upload. If a job is still working on it then, it goes as soon as the job ends. "Delete now" removes it at once.</li>
          <li>We analyse it on our own server. The sound is not sent to any other company.</li>
          <li>Before each upload you confirm that you may use the file. We keep a record of that: your user ID, the time, a fingerprint of the file (a code that can't be turned back into the song) and the version of the terms. It is kept for <ToFill>how long, lawyer to decide</ToFill>.</li>
        </ul>
      </section>
      <section>
        <h2>4. The microphone</h2>
        <p>We use it only after you start it and your browser has asked you. The tuner works inside your browser and sends nothing. Live analysis sends the sound to our server while it runs and stores none of it. A recording you make to analyse is treated like an uploaded song.</p>
      </section>
      <section>
        <h2>5. What is saved to your account</h2>
        <p>So that you find it on your other devices, these are stored with Supabase until you delete them:</p>
        <ul>
          <li>your Library: file names, chords, key, tempo, your chord corrections, transpose, capo and practice choices, and any lyrics you added earlier</li>
          <li>your chats on the Assistant page</li>
          <li>your practice log: song names, times, speeds and the chords you found hard</li>
        </ul>
      </section>
      <section>
        <h2>6. What stays in your browser</h2>
        <p>Your settings and profile (name, picture, bio, links), fingerstyle notes, community posts, custom tunings and a copy of everything in section 5 stay in this browser. So do the files of the last 3 songs, so they still play after a refresh, and what keeps you signed in. Community posts are not sent to anyone. We don't use cookies for advertising.</p>
      </section>
      <section>
        <h2>7. The AI tutor and assistant</h2>
        <p>
          When you ask a question we send Google (Gemini) your question, the last messages of that chat and, if a song is open, its file name or title, key, tempo, chords and difficulty and the chords you find hard. We do not send your name, email or audio. Please don't write
          private things in a question. How long Google keeps it depends on our agreement with Google: <ToFill>check the paid Gemini API terms and link them</ToFill>.
        </p>
        <ul>
          <li>We store how many questions you asked today, to keep the daily limit. The count is replaced the next day.</li>
          <li>General answers are kept with the words of the question, without your name or ID, so we can reuse them for the same question. Don't put personal details in a question.</li>
        </ul>
      </section>
      <section>
        <h2>8. Server records</h2>
        <p>
          For every request our server writes down the time, the page address, your network (IP) address, your user ID if you are signed in, and whether it worked. We use this to keep the service running and to stop abuse. It is kept for <ToFill>number of days, set it on the server</ToFill>.
        </p>
      </section>
      <section>
        <h2>9. Other companies your browser contacts</h2>
        <ul>
          <li>Google Fonts (fonts.googleapis.com and fonts.gstatic.com), for the lettering of the pages.</li>
          <li>GitHub Pages (gleitz.github.io), for the instrument sounds when you play a chord.</li>
          <li>Supabase, for signing in and for section 5.</li>
        </ul>
        <p>Like every website, they see your IP address and your type of browser. Our server runs at <ToFill>hosting company and country</ToFill>.</p>
      </section>
      <section>
        <h2>10. Deleting and copying your data</h2>
        <ul>
          <li>Songs on the server: "Delete now" on the Upload, Analysis, Sheet, Timeline and Privacy settings pages.</li>
          <li>Library songs, chats and practice history: delete them in the app. They then go from your account too.</li>
          <li>Everything in this browser: Settings, "Delete all my data".</li>
          <li>A copy of your data: Settings, Account, "Export my data".</li>
          <li>Your whole account: write to <ToFill>support email</ToFill>. <ToFill>there is no button for this in the app yet</ToFill></li>
        </ul>
      </section>
      <section>
        <h2>11. Children</h2>
        <p><ToFill>minimum age, and how a parent agrees for a child, as Indian law (the DPDP Act) requires</ToFill></p>
      </section>
      <section>
        <h2>12. Your rights, and complaints</h2>
        <p>
          You can ask what we hold about you, have it corrected or deleted, and take back your consent. Write to <ToFill>grievance officer's name and email</ToFill>. If you are not happy with the answer you can complain to <ToFill>the authority, lawyer to confirm</ToFill>.
        </p>
      </section>
      <section>
        <h2>13. Changes</h2>
        <p>We will tell you in the app before an important change takes effect. The <Link to="/terms" className="underline">Terms of use</Link> also apply.</p>
      </section>
    </LegalPage>
  );
}
