import { NavLink } from 'react-router-dom'
import { Ear } from 'lucide-react'
import { NAV_ITEMS } from './navItems.js'

export default function Sidebar() {
  return (
    <aside className="sidebar">
      <div className="sidebar__brand">
        <span className="sidebar__logo" aria-hidden="true"><Ear size={18} /></span>
        <span className="sidebar__name"><strong>ALM</strong><small>Assistive Listening</small></span>
      </div>
      <nav aria-label="Main">
        <ul className="sidebar__list">
          {NAV_ITEMS.map(({ path, label, icon: Icon }) => (
            <li key={path}>
              <NavLink to={path} end={path === '/'} className="sidebar__link" title={label}>
                <Icon size={18} aria-hidden="true" />
                <span>{label}</span>
              </NavLink>
            </li>
          ))}
        </ul>
      </nav>
      <p className="sidebar__foot">Version 0.1</p>
    </aside>
  )
}
